"""Generate C code that encodes text like a Hugging Face ``tokenizer.json``.

Supported so far: BPE, byte-level (GPT-2 style) or over characters
(Llama-2 / SentencePiece style: ``byte_fallback``, ``unk_token``,
``fuse_unk``), the NFC, NFKC, NFD, NFKD and StripAccents normalizers, the ``Replace`` (of one
character) and
``Prepend`` normalizers of BPE over characters, ``Split``, ``Digits``,
``Punctuation`` and ``ByteLevel`` pre-tokenizers (splits also after
ByteLevel), ``Metaspace`` (split false) for BPE over characters, added
tokens and the special tokens of ``TemplateProcessing``,
``RobertaProcessing`` and ``BertProcessing``, ``truncation`` and
``padding`` (of one text); the chat template
(:mod:`.chat`).  Everything else raises
:class:`UnsupportedError` with the reason.

The generated code follows the C code requirements of ``AGENTS.md``: no
dynamic memory, a constant stack, ``static const`` tables, no C library calls
and algorithms that can be vectorized.  Its one external symbol is::

    size_t <prefix>_encode(const char *text, size_t len, uint32_t *ids, size_t cap);

It returns the number of ids, or ``(size_t)-1`` when *cap* is too small;
``cap >= len`` always suffices with byte-level BPE and WordPiece,
``cap >= 3 * len`` with Unigram (its lattice), ``cap >= 4 * len`` with NFC,
``cap >= 15 * len`` with NFKC, ``cap >= 5 * len`` with NFD, ``cap >= 15 * len``
with NFKD (with byte-level BPE), more with StripAccents (a stage that
copies its text: 2 * len alone, 26 * len after NFKD),
``cap >= k * len`` with BPE over characters (*k*
from the byte fallback of Replace, Prepend and Metaspace) and with
BertNormalizer and Precompiled (*k* from their growth, 5 for
bert-base-uncased, 147 for t5-base; in a Sequence the stages' bounds
compound: 1634 for xlnet), *k* stated in the generated code,
plus the number of special tokens the post-processor adds (*ids* is also
the workspace of BPE, Unigram and the normalizers; truncation cuts the
encoded text, so it lowers no bound), with padding at least the fixed
length (rounded up to the multiple) or plus the multiple less 1.
"""

from __future__ import annotations

import functools
import json
import math
import re
import string
from dataclasses import dataclass, field
from fractions import Fraction

import emx_regex_cgen
from emx_regex_cgen import parser as rxp

from . import bert as _bert
from . import category_data
from . import chat as _chat
from . import nfc as _nfc
from . import precompiled as _precompiled

__all__ = ["UnsupportedError", "generate"]

# The pre-tokenizer regex of ByteLevel with use_regex (GPT-2).
BYTE_LEVEL_REGEX = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

_REGEX_META = set("\\.^$|?*+()[]{}")


class UnsupportedError(NotImplementedError):
    """The tokenizer uses a feature the generator does not support yet."""


def bytes_to_unicode() -> dict[int, str]:
    """The byte-to-character map of ByteLevel (GPT-2's ``bytes_to_unicode``)."""
    keep = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    out = {b: chr(b) for b in keep}
    n = 0
    for b in range(256):
        if b not in out:
            out[b] = chr(256 + n)
            n += 1
    return out


@dataclass
class _Level:
    """One split of the pre-tokenizer: a regex, the parts it keeps.  A level
    after ByteLevel sees its characters, one per byte (*byte_level*): its
    regex is compiled over bytes."""

    regex: str
    keep_matches: bool
    keep_gaps: bool
    byte_level: bool = False


# A Split pattern after ByteLevel is compiled over bytes as it is when it
# has only these characters (ASCII alphanumerics map to themselves) and no
# construct Oniguruma reads differently ("x{n}?" is optional, "{,n}" a range).
_BYTE_SAFE = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ[]-{},+*?|()")


def _byte_safe(regex: str) -> bool:
    """Whether *regex* matches the same over bytes as over the ByteLevel
    characters: only _BYTE_SAFE and escaped ASCII punctuation (both map to
    themselves), nothing Oniguruma reads differently."""
    if "}?" in regex or "{," in regex or "(?" in regex:
        return False
    i = 0
    while i < len(regex):
        if regex[i] == "\\":
            if i + 1 == len(regex) or regex[i + 1] not in string.punctuation:
                return False
            i += 2
        elif regex[i] in _BYTE_SAFE:
            i += 1
        else:
            return False
    return True


def _class_regex(ranges: list[tuple[int, int]], byte_level: bool, runs: bool) -> str:
    """A class of code points; after ByteLevel the class of the bytes whose
    ByteLevel character is in it."""
    if byte_level:
        cps = {c for a, b in ranges for c in range(a, b + 1)}
        b2u = bytes_to_unicode()
        cls = "".join(f"\\x{b:02X}" for b in range(256) if ord(b2u[b]) in cps)
    else:
        cls = "".join(f"\\x{{{a:X}}}" if a == b else f"\\x{{{a:X}}}-\\x{{{b:X}}}"
                      for a, b in ranges)
    return f"[{cls}]" + ("+" if runs else "")


# WhitespaceSplit (and the first level of BertPreTokenizer): Rust's
# char::is_whitespace removed.
_WHITESPACE_SPLIT = _Level(_class_regex(_bert.WHITESPACE, False, True), False, True)


def _split_level(node: dict, byte_level: bool) -> _Level:
    kind = node["type"]
    if kind == "Digits":  # each numeric character alone, or runs (Contiguous)
        runs = not node.get("individual_digits", False)
        return _Level(_class_regex(category_data.NUMERIC, byte_level, runs), True, True,
                      byte_level)
    if kind == "Punctuation":
        behavior = node.get("behavior", "Isolated")
        if behavior not in ("Isolated", "Contiguous", "Removed"):
            raise UnsupportedError(f"Punctuation behavior {behavior}")
        regex = _class_regex(category_data.PUNCTUATION, byte_level, behavior == "Contiguous")
        return _Level(regex, behavior != "Removed", True, byte_level)
    pattern = node["pattern"]
    if "Regex" in pattern:
        regex = pattern["Regex"]
    else:
        literal = pattern["String"]
        if not literal:
            raise UnsupportedError("Split with an empty string pattern")
        regex = "".join("\\" + c if c in _REGEX_META else c for c in literal)
    if byte_level and not _byte_safe(regex):
        raise UnsupportedError("Split after ByteLevel with a non-ASCII-alphanumeric pattern")
    behavior = node["behavior"]
    invert = node.get("invert", False)
    if behavior == "Isolated":
        return _Level(regex, True, True, byte_level)
    if behavior == "Removed":  # keeps the parts whose flag is false
        return _Level(regex, invert, not invert, byte_level)
    raise UnsupportedError(f"Split behavior {behavior}")


def _char_levels(node: dict | None, norm: _Norm) -> list[_Level]:
    """The splits of the pre-tokenizer of a model over characters (no
    ByteLevel); WhitespaceSplit removes white space; BertPreTokenizer is
    two: white space removed, then each punctuation character (ASCII or P*,
    as Punctuation's) isolated.
    A Split of a string whose first character the normalizer replaces never
    matches and is left out (gemma: Replace " " by U+2581, Split " "), unless
    NFC / NFKC after the replacement makes it again."""
    nodes = [] if node is None else (
        node.get("pretokenizers", []) if node["type"] == "Sequence" else [node])
    left = set("".join(norm.charmap.values()) + norm.prefix)
    # (NFC / NFKC after the map can make the character again: U+00A0 ' ')
    gone = "map" in norm.steps and "nfc" not in norm.steps[norm.steps.index("map"):]
    levels = []
    for child in nodes:
        literal = child.get("pattern", {}).get("String") if child["type"] == "Split" else None
        if (gone and literal and not child.get("invert") and ord(literal[0]) in norm.charmap
                and literal[0] not in left):
            continue
        if child["type"] not in ("Split", "Digits", "Punctuation", "BertPreTokenizer",
                                 "WhitespaceSplit"):
            raise UnsupportedError(f"pre-tokenizer {child['type']}")
        if norm.charmap or norm.prefix:
            raise UnsupportedError("pre-tokenizer splits with normalizer Replace / Prepend")
        if child["type"] == "WhitespaceSplit":
            levels.append(_WHITESPACE_SPLIT)
        elif child["type"] == "BertPreTokenizer":
            levels += [_WHITESPACE_SPLIT,
                       _Level(_class_regex(category_data.PUNCTUATION, False, False), True, True)]
        else:
            levels.append(_split_level(child, False))
    return levels


def _metaspace(node: dict | None, norm: _Norm) -> _Norm | None:
    """A Metaspace pre-tokenizer (alone, split false) as the normalization of
    the word function, else None: spaces become the replacement, which is
    prepended per prepend_scheme to a segment not starting with it."""
    nodes = [] if node is None else (
        node.get("pretokenizers", []) if node["type"] == "Sequence" else [node])
    if not any(child["type"] == "Metaspace" for child in nodes):
        return None
    if len(nodes) != 1:
        raise UnsupportedError("pre-tokenizer Metaspace with other pre-tokenizers")
    meta = nodes[0]
    if meta.get("split", True):
        raise UnsupportedError("pre-tokenizer Metaspace with split")
    if norm.nfc or norm.bert or norm.charmap or norm.prefix or norm.regex:
        raise UnsupportedError("pre-tokenizer Metaspace with a normalizer")
    rep = meta["replacement"]
    scheme = _prepend_scheme(meta)
    if scheme not in ("always", "first", "never"):
        raise UnsupportedError(f"Metaspace prepend_scheme {scheme}")
    return _Norm(charmap={} if rep == " " else {ord(" "): rep},
                 meta="" if scheme == "never" else rep, meta_first=scheme == "first")


def _prepend_scheme(node: dict) -> str:
    """The prepend_scheme of a Metaspace (pre-tokenizer or decoder); older
    files have add_prefix_space instead (true: always)."""
    return node.get("prepend_scheme") or (
        "always" if node.get("add_prefix_space", True) else "never")


def _metaspace_split(node: dict | None) -> tuple[dict | None, tuple[str, bool] | None]:
    """A Metaspace pre-tokenizer with split, the last one (Unigram), as its
    own stage: the other pre-tokenizers and (the replacement, whether it is
    prepended: prepend_scheme always); else *node* and None."""
    nodes = [] if node is None else (
        node.get("pretokenizers", []) if node["type"] == "Sequence" else [node])
    at = [i for i, child in enumerate(nodes) if child["type"] == "Metaspace"]
    if not at:
        return node, None
    if at != [len(nodes) - 1]:
        raise UnsupportedError("pre-tokenizer Metaspace before other pre-tokenizers or twice")
    meta = nodes[-1]
    if not meta.get("split", True):
        raise UnsupportedError("Unigram with Metaspace without split")
    scheme = _prepend_scheme(meta)
    if scheme not in ("always", "never"):
        # (first: only the segment at the start of the original text, also
        # after the white space a pre-tokenizer before removed)
        raise UnsupportedError(f"Metaspace prepend_scheme {scheme} with split")
    rest = nodes[:-1]
    return ({"type": "Sequence", "pretokenizers": rest} if rest else None,
            (meta["replacement"], scheme == "always"))


def _metaspace_c(prefix: str, nxt: str, replacement: str, prepend: bool) -> str:
    """The Metaspace stage (split): tokenizers' Metaspace::pre_tokenize.  A
    part goes to the end of ids[0, cap): never over *s*, which a normalizer
    stage in front leaves after it (it passes the ids before its text)."""
    p, none = prefix, f"{prefix.upper()}_NONE"
    r = replacement.encode("utf-8")
    test = " && ".join(f"s[i + {k}] == 0x{b:02X}u" for k, b in enumerate(r))
    head = "lead = true;" if prepend else "lead = false; /* prepend_scheme never */"
    front = ("and the replacement goes in front of\n * a segment not starting with it"
             if prepend else "and nothing goes in front of a\n * segment (prepend_scheme never)")
    return f"""{_c_bytes(f"{p}_mrep", r)}
/* Whether the replacement starts at s[i] (of s[0, n)). */
static bool {p}_isrep(const unsigned char *s, size_t n, size_t i)
{{
    return n - i >= {len(r)}u && {test};
}}

/* Metaspace with split like tokenizers': spaces become the replacement
 * (U+{ord(replacement):04X}), the segment is cut in front of every
 * replacement (merged with the part after it), {front}.  Each part, built at
 * the end of the ids buffer, goes to {nxt} with the buffer before it.  A
 * part's end depends on its start: serial. */
static size_t {p}_meta(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                       size_t out)
{{
    size_t i = 0;
    while (i < n) {{
        size_t r = i, k, m, text, j;
        unsigned char *t;
        bool lead;
        if (s[i] == 0x20u) {{
            r = i + 1;
            lead = true;
        }} else if ({p}_isrep(s, n, i)) {{
            r = i + {len(r)}u;
            lead = true;
        }} else {{ /* only at the start */
            {head}
        }}
        for (k = r; k < n && s[k] != 0x20u && !{p}_isrep(s, n, k); k++) {{
        }}
        m = (lead ? {len(r)}u : 0u) + (k - r);
        if (m > 4 * (cap - out))
            return {none};
        text = 4 * cap - m;
        t = (unsigned char *)ids + text;
        for (j = 0; lead && j < {len(r)}u; j++)
            t[j] = {p}_mrep[j];
        for (j = r; j < k; j++)
            t[(lead ? {len(r)}u : 0u) + j - r] = s[j];
        out = {nxt}(t, m, ids, text / 4, out);
        if (out == {none})
            return out;
        i = k;
    }}
    return out;
}}
"""


def _pre_tokenizer_levels(node: dict | None) -> list[_Level]:
    """The splits of the pre-tokenizer, in order; ByteLevel once (the
    levels after it see one character per byte)."""
    if node is None:
        raise UnsupportedError("BPE without a ByteLevel pre-tokenizer")
    nodes = node.get("pretokenizers", []) if node["type"] == "Sequence" else [node]
    for child in nodes:
        if child["type"] not in ("Split", "Digits", "Punctuation", "ByteLevel",
                                 "WhitespaceSplit"):
            raise UnsupportedError(f"pre-tokenizer {child['type']}")
    kinds = [child["type"] for child in nodes]
    if "ByteLevel" not in kinds:
        raise UnsupportedError("BPE without a ByteLevel pre-tokenizer")
    if kinds.count("ByteLevel") > 1:
        raise UnsupportedError("ByteLevel pre-tokenizer twice")
    at = kinds.index("ByteLevel")
    byte_level = nodes[at]
    if byte_level.get("add_prefix_space", False):
        raise UnsupportedError("ByteLevel add_prefix_space")
    levels = [_WHITESPACE_SPLIT if child["type"] == "WhitespaceSplit"
              else _split_level(child, False) for child in nodes[:at]]
    if byte_level.get("use_regex", True):
        levels.append(_Level(BYTE_LEVEL_REGEX, True, True))
    # After ByteLevel no character is white space: WhitespaceSplit is a no-op.
    levels += [_split_level(child, True) for child in nodes[at + 1:]
               if child["type"] != "WhitespaceSplit"]
    return levels


@dataclass
class _Norm:
    """The normalizer: NFC (*compat*: NFKC; not *compose*: NFD, NFKD), or a map of characters to
    strings (Replace) and a prefix of every non-empty segment (Prepend).  For the word function of
    BPE over characters also the Metaspace pre-tokenizer: *meta*, the
    replacement prepended to a segment that does not start with it (only to
    the one at the start of the text with *meta_first*).  *regex*: the
    Replaces of a regex (pattern, content), also of a string other than one
    character or by nothing (escaped), in order, before the map and the
    prefix (Unigram only).  *steps*: the normalizers in their order, each
    ("nfc", "bert", "precompiled", "strip": StripAccents, "map": the map
    and the prefix, or ("regex", i)) once; as stages of the pipeline they
    run in it."""

    nfc: bool = False
    compat: bool = False  # (nfc) NFKC
    compose: bool = True  # (nfc) else NFD / NFKD
    bert: _bert.Bert | None = None  # BertNormalizer
    precompiled: _precompiled.Charsmap | None = None
    charmap: dict[int, str] = field(default_factory=dict)
    prefix: str = ""
    meta: str = ""
    meta_first: bool = False
    regex: list[tuple[str, str]] = field(default_factory=list)
    steps: list[str | tuple[str, int]] = field(default_factory=list)

    def apply(self, text: str) -> str:
        """*text* normalized (the content of a normalized added token; no
        Replace of a regex)."""
        for step in self.steps:
            if step == "nfc":
                text = (_nfc.nfc(text, self.compat) if self.compose
                        else "".join(map(chr, _nfc.nfd(text, self.compat))))
            elif step == "bert":
                assert self.bert
                text = _bert.normalize(text, self.bert)
            elif step == "precompiled":
                assert self.precompiled
                text = self.precompiled.normalize(text)
            elif step == "strip":
                text = "".join(c for c in text if ord(c) not in _marks())
            elif step == "map":
                mapped = "".join(self.charmap.get(ord(c), c) for c in text)
                text = self.prefix + mapped if mapped else mapped
            else:
                raise ValueError(f"normalizer step {step} has no Python form")
        return text


def _form(norm: _Norm) -> str:
    """The name of *norm*'s Unicode form (NFC also where it has none)."""
    return ("NFK" if norm.compat else "NF") + ("C" if norm.compose else "D")


def _normalizer(node: dict | None) -> _Norm:
    """The normalizer (alone or a Sequence); None or an empty Sequence: none."""
    nodes = [] if node is None else (
        node.get("normalizers", []) if node["type"] == "Sequence" else [node])
    norm = _Norm()
    for child in nodes:
        kind = child["type"]
        if kind in ("NFC", "NFKC", "NFD", "NFKD"):
            # Adjacent forms are one: compatibility if one is, composed if
            # the last is (NFKC of NFD is NFKC, NFD of NFKC is NFKD).
            if norm.nfc and norm.steps[-1] != "nfc":
                # (one stage: its form, its tables)
                raise UnsupportedError("normalizer NFC / NFKC / NFD / NFKD twice, apart")
            norm.nfc = True
            norm.compat = norm.compat or kind.startswith("NFK")
            norm.compose = kind.endswith("C")
            if not norm.steps or norm.steps[-1] != "nfc":
                norm.steps.append("nfc")
        elif kind == "Replace" and not ("Regex" in child["pattern"]
                                        or "String" in child["pattern"]):
            raise UnsupportedError("normalizer Replace of no string or regex")
        elif kind == "Replace" and ("Regex" in child["pattern"] or len(
                child["pattern"]["String"]) != 1 or not child["content"]):
            # A string other than one character, or by nothing: its leftmost
            # matches, not overlapping, are those of it as a regex.
            src = child["pattern"].get("String")
            if src == "":
                raise UnsupportedError("normalizer Replace of an empty string")
            if norm.charmap or norm.prefix:
                # (a regex scans the text: the map does not compose with it)
                what = "a regex" if src is None else "a string or by nothing"
                raise UnsupportedError(f"normalizer Replace of {what} after Replace / Prepend")
            regex = child["pattern"]["Regex"] if src is None else "".join(
                "\\" + c if c in _REGEX_META else c for c in src)
            norm.steps.append(("regex", len(norm.regex)))
            norm.regex.append((regex, child["content"]))
        elif kind == "Replace":  # of one character by a string
            src, dst = child["pattern"]["String"], child["content"]
            _map_step(norm)
            # Earlier replacements and the prefix are replaced as well.
            norm.charmap = {c: s.replace(src, dst) for c, s in norm.charmap.items()}
            norm.charmap.setdefault(ord(src), dst)
            norm.prefix = norm.prefix.replace(src, dst)
        elif kind == "BertNormalizer":
            if len(nodes) != 1:
                raise UnsupportedError("normalizer BertNormalizer with other normalizers")
            norm.bert = _bert.Bert.of(child)
            norm.steps.append("bert")
        elif kind == "Precompiled":
            if norm.precompiled:  # (one stage: its charsmap, its tables)
                raise UnsupportedError("normalizer Precompiled twice")
            norm.precompiled = _precompiled.Charsmap.of(child.get("precompiled_charsmap"))
            norm.steps.append("precompiled")
        elif kind == "StripAccents":
            if "strip" in norm.steps and norm.steps[-1] != "strip":
                # (one stage, like the forms)
                raise UnsupportedError("normalizer StripAccents twice, apart")
            if not norm.steps or norm.steps[-1] != "strip":  # (twice in a row: once)
                norm.steps.append("strip")
        elif kind == "Prepend":  # to a non-empty string; Replace keeps it non-empty
            _map_step(norm)
            norm.prefix = child["prepend"] + norm.prefix
        else:
            raise UnsupportedError(f"normalizer {kind}")
    return norm


def _map_step(norm: _Norm) -> None:
    """A Replace of a character or a Prepend: the map step, the one after
    the last (they compose into one map and prefix)."""
    if norm.steps and norm.steps[-1] == "map":
        return
    if "map" in norm.steps:
        raise UnsupportedError("normalizer Replace / Prepend apart")
    norm.steps.append("map")


def _special_ids(node: dict | None) -> tuple[list[int], list[int]]:
    """The ids the post-processor puts before and after those of the text
    (``encode`` adds special tokens: the single template).  ByteLevel only
    trims offsets."""
    nodes = [] if node is None else (
        node.get("processors", []) if node["type"] == "Sequence" else [node])
    for child in nodes:
        if child["type"] not in ("ByteLevel", "TemplateProcessing", "RobertaProcessing",
                                 "BertProcessing"):
            raise UnsupportedError(f"post-processor {child['type']}")
    adding = [child for child in nodes if child["type"] != "ByteLevel"]
    if len(adding) > 1:
        raise UnsupportedError("two post-processors that add special tokens")
    if not adding:
        return [], []
    post = adding[0]
    if post["type"] != "TemplateProcessing":  # [CLS] $A [SEP]
        return [post["cls"][1]], [post["sep"][1]]
    before: list[int] = []
    after: list[int] = []
    seqs = 0
    for item in post["single"]:
        if "Sequence" in item:
            if item["Sequence"]["id"] != "A":
                raise UnsupportedError("TemplateProcessing single with $B")
            seqs += 1
        else:
            ids = post["special_tokens"][item["SpecialToken"]["id"]]["ids"]
            (after if seqs else before).extend(ids)
    if seqs != 1:
        raise UnsupportedError("TemplateProcessing single without exactly one $A")
    return before, after


def _cut_pad(tok: dict, nspecial: int) -> tuple[int | None, bool, tuple[int, int, bool, int]
                                                      | None]:
    """tokenizers' truncation and padding of one text with *nspecial*
    special tokens: the most ids of the text (None: all), whether its last
    are kept, and the padding (the fixed length or 0, else the multiple of
    the length, whether in front, the id), None for none."""
    limit, last = None, False
    trunc = tok.get("truncation")
    if trunc is not None:
        if trunc["strategy"] == "OnlySecond":
            # (tokenizers fails to cut one text)
            raise UnsupportedError("truncation strategy OnlySecond")
        # (with fewer than the special tokens tokenizers 0.23.3 cuts nothing)
        if trunc["max_length"] >= nspecial:
            limit = trunc["max_length"] - nspecial
            if 0 < limit <= trunc["stride"]:
                # (tokenizers panics when it cuts)
                raise UnsupportedError("truncation stride >= max_length less the special "
                                       "tokens")
            last = trunc["direction"] == "Left"
    pad = tok.get("padding")
    if pad is None:
        return limit, last, None
    # Fixed pads to its length rounded up to the multiple, BatchLongest one
    # text only to the multiple.
    multiple = pad.get("pad_to_multiple_of") or 0
    if isinstance(pad["strategy"], dict):
        fixed = pad["strategy"]["Fixed"]
        fixed = -(-fixed // multiple) * multiple if multiple > 1 else fixed
        multiple = 0
    else:
        fixed = 0
    if not fixed and multiple <= 1:
        return limit, last, None
    return limit, last, (fixed, multiple, pad["direction"] == "Left", pad["pad_id"])


# The roles of tokenizer_config.json (``<role>_token``) that get a constant.
SPECIAL_ROLES = ("bos", "eos", "unk", "pad", "sep", "cls", "mask")


def config_token(value) -> str | None:
    """The content of a ``<role>_token`` of tokenizer_config.json: a string,
    a serialized AddedToken (``{"content": ...}``) or null."""
    if isinstance(value, dict):
        value = value.get("content")
    return value if isinstance(value, str) and value else None


def special_roles(tok: dict, config: dict | None) -> dict[str, int]:
    """The id of every role *config* names a token for that the tokenizer
    has, as ``Tokenizer.token_to_id``: an added token, else the model's."""
    ids = {t["content"]: t["id"] for t in tok.get("added_tokens", [])}
    vocab = tok["model"].get("vocab")
    roles = {}
    for role in SPECIAL_ROLES:
        content = config_token((config or {}).get(f"{role}_token"))
        if content is None:
            continue
        i = ids.get(content, vocab.get(content) if isinstance(vocab, dict) else None)
        if i is not None:
            roles[role] = i
    return roles


def _macro_name(content: str) -> str:
    """The name part of a token's constant: the ASCII letters and digits,
    words joined by "_", END_ for a closing marker: <|im_start|> IM_START,
    </s> END_S, [/INST] END_INST, <｜begin▁of▁sentence｜> BEGIN_OF_SENTENCE."""
    name = re.sub(r"[^0-9A-Za-z]+", "_", content).strip("_").upper()
    if name and re.match(r"[^0-9A-Za-z]*/", content):
        name = "END_" + name
    return name


def _comment(content: str) -> str:
    """*content* safe inside a C comment: ASCII, no comment end."""
    return json.dumps(content).replace("*/", "*\\/").replace("??", "?\\?")


def _special_constants(prefix: str, tok: dict, config: dict | None) -> tuple[str, list[str]]:
    """The named constants of the special token ids: ``<P>_<ROLE>_ID`` per
    role of *config* (BOS, EOS, ...) and ``<P>_ID_<NAME>`` per special added
    token, with the lines of the test driver that print them."""
    up = prefix.upper()
    contents = {t["id"]: t["content"] for t in tok.get("added_tokens", [])}
    lines = ["/* The ids of the special tokens: per role of tokenizer_config.json,",
             " * then per special added token. */"]
    prints = []
    for role, i in special_roles(tok, config).items():
        name = f"{up}_{role.upper()}_ID"
        what = _comment(contents[i]) if i in contents else f"id {i}"
        lines.append(f"#define {name} {i}u /* {what} */")
        prints.append(f'        printf("{role} %lu\\n", (unsigned long){name});')
    used: set[str] = set()
    for t in sorted(tok.get("added_tokens", []), key=lambda t: t["id"]):
        if not t.get("special") or not t["content"]:
            continue
        name = _macro_name(t["content"]) or f"TOKEN_{t['id']}"
        while name in used:  # the same name for several tokens: the later get the id
            name += f"_{t['id']}"
        used.add(name)
        lines.append(f"#define {up}_ID_{name} {t['id']}u /* {_comment(t['content'])} */")
        prints.append(f'        printf("id %lu\\n", (unsigned long){up}_ID_{name});')
    return ("\n".join(lines) if prints else ""), prints


def _byte_level(tok: dict) -> bool:
    """Byte-level BPE (a ByteLevel pre-tokenizer), else BPE over characters."""
    node = tok.get("pre_tokenizer")
    nodes = [] if node is None else (
        node.get("pretokenizers", []) if node["type"] == "Sequence" else [node])
    return any(child["type"] == "ByteLevel" for child in nodes)


def _wordpiece_model(tok: dict) -> bool:
    """Whether the model is WordPiece: by its type, or without one (as in
    bert-base-uncased) by the fields only WordPiece has, as tokenizers
    deserializes an untagged model."""
    model = tok["model"]
    if "type" in model:
        return model["type"] == "WordPiece"
    return "merges" not in model and {"vocab", "unk_token", "continuing_subword_prefix",
                                      "max_input_chars_per_word"} <= set(model)


def _check_unsupported(tok: dict) -> _Norm:
    """Raise for what is not supported; returns the normalizer."""
    norm = _normalizer(tok.get("normalizer"))
    before, after = _special_ids(tok.get("post_processor"))
    _cut_pad(tok, len(before) + len(after))
    model = tok["model"]
    if norm.regex and model.get("type") != "Unigram":
        # (a stage of the pipeline; the word function of BPE over characters
        # replaces characters only)
        raise UnsupportedError("normalizer Replace of a regex, a string or by nothing "
                               "(Unigram only)")
    if _wordpiece_model(tok):
        if _byte_level(tok):
            raise UnsupportedError("WordPiece with a ByteLevel pre-tokenizer")
        if norm.nfc or norm.charmap or norm.prefix:
            raise UnsupportedError(f"WordPiece with normalizer {_form(norm)} / Replace / Prepend")
        if "strip" in norm.steps:
            raise UnsupportedError("WordPiece with normalizer StripAccents")
        if model.get("unk_token") not in model["vocab"]:
            # (tokenizers fails to encode a word without tokens)
            raise UnsupportedError("WordPiece unk_token not in the vocabulary")
        return norm
    if model.get("type") == "Unigram":
        if _byte_level(tok):
            raise UnsupportedError("Unigram with a ByteLevel pre-tokenizer")
        if norm.bert:
            raise UnsupportedError("Unigram with normalizer BertNormalizer")
        if model.get("unk_id") is None:
            # (tokenizers fails to encode a character without a token)
            raise UnsupportedError("Unigram without unk_id")
        if not 0 <= model["unk_id"] < len(model["vocab"]):
            # (tokenizers refuses it: UnkIdNotInVocabulary, EmptyVocabulary)
            raise UnsupportedError("Unigram unk_id not in the vocabulary")
        return norm
    if model.get("type", "BPE") != "BPE" or "merges" not in model:
        raise UnsupportedError(f"model {model.get('type')}")
    if model.get("dropout"):
        raise UnsupportedError("BPE dropout")
    if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
        raise UnsupportedError("BPE continuing_subword_prefix / end_of_word_suffix")
    if _byte_level(tok):
        if model.get("byte_fallback"):
            raise UnsupportedError("byte-level BPE with byte_fallback")
        if norm.charmap or norm.prefix:
            raise UnsupportedError("byte-level BPE with normalizer Replace / Prepend")
    else:
        if norm.nfc or norm.bert or norm.precompiled:
            raise UnsupportedError(f"BPE over characters with {_form(norm)} / BertNormalizer / "
                                   "Precompiled")
        if "strip" in norm.steps:
            raise UnsupportedError("BPE over characters with StripAccents")
        if model.get("ignore_merges"):
            raise UnsupportedError("BPE over characters with ignore_merges")
        unk = model.get("unk_token")
        if unk is not None and unk not in model["vocab"]:
            raise UnsupportedError("unk_token not in the vocabulary")
    return norm


# --- C emission helpers ----------------------------------------------------


def _c_array(ctype: str, name: str, values, per_line: int = 12) -> str:
    values = list(values)
    if not values:
        values = [0]  # C has no empty arrays; the length constant says 0
    rows = [
        "    " + ", ".join(str(v) for v in values[i:i + per_line])
        for i in range(0, len(values), per_line)
    ]
    return f"static const {ctype} {name}[{len(values)}] = {{\n" + ",\n".join(rows) + "\n};\n"


def _c_bytes(name: str, data: bytes) -> str:
    return _c_array("uint8_t", name, data, per_line=20)


def _replace_c(prefix: str, norm: _Norm, nxt: str) -> str:
    """The Replace / Prepend stage (Unigram, whose word function has no
    normalizer; BPE over characters with normalized added tokens, whose
    word function then has none): s[0, n) normalized to the end of the ids buffer (sized
    first, then written), then passed to *nxt* with the ids buffer before
    it.  The prefix before a non-empty part, each character of the map by
    its string (a key's UTF-8 lead byte starts a character: matched at a
    character's start only), any other byte itself.  The scan is serial by
    nature: a replacement's place in the text is the sum of the lengths
    before it, and a character's length (1 to 4 bytes) decides where the
    next starts; no data-parallel form exists.  The map is a few
    characters (Replace of one character each): searched in order."""
    p = prefix
    none = f"{p.upper()}_NONE"
    pmap = sorted(norm.charmap.items())
    keys = [chr(c).encode() for c, _ in pmap]
    vals = [dst.encode() for _, dst in pmap]
    pre = norm.prefix.encode()
    koff = [0]
    voff = [0]
    for k, v in zip(keys, vals):
        koff.append(koff[-1] + len(k))
        voff.append(voff[-1] + len(v))
    put_pre = (f"\n    if (n != 0)\n        for (i = 0; i < {len(pre)}; i++)\n"
               f"            *d++ = {p}_rpre[i];") if pre else ""
    parts = ([
        _c_bytes(f"{p}_rkey", b"".join(keys)), _c_bytes(f"{p}_rval", b"".join(vals)),
        _c_array("uint32_t", f"{p}_rkoff", koff), _c_array("uint32_t", f"{p}_rvoff", voff),
    ] if pmap else []) + ([_c_bytes(f"{p}_rpre", pre)] if pre else [])
    loop = f"""
    size_t j, m, kl, vl;
    for (j = 0; j < {len(pmap)}; j++) {{
        kl = {p}_rkoff[j + 1] - {p}_rkoff[j];
        if (n - i < kl)
            continue;
        for (m = 0; m < kl && s[i + m] == {p}_rkey[{p}_rkoff[j] + m]; m++)
            ;
        if (m < kl)
            continue;
        vl = {p}_rvoff[j + 1] - {p}_rvoff[j];
        if (d != NULL)
            for (m = 0; m < vl; m++)
                d[m] = {p}_rval[{p}_rvoff[j] + m];
        *k = kl;
        return vl;
    }}""" if pmap else "\n    (void)n;  /* (Prepend alone: every byte itself) */"
    return "".join(parts) + f"""
/* The replacement of the character (or byte) at s[i] (i < n): its length,
 * its bytes to d (NULL: only counted); *k the bytes it replaces. */
static size_t {p}_rrun(const unsigned char *s, size_t n, size_t i, size_t *k,
                       unsigned char *d)
{{{loop}
    if (d != NULL)
        d[0] = s[i];
    *k = 1;
    return 1;
}}

static size_t {p}_replace(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                         size_t out)
{{
    size_t i, k, w, t, room, text;
    unsigned char *d;
    if (cap > {none} / 4)
        cap = {none} / 4;
    room = 4 * (cap - out);
    t = n != 0 ? {len(pre)} : 0;
    if (t > room)
        return {none};
    for (i = 0; i < n; i += k) {{
        w = {p}_rrun(s, n, i, &k, NULL);
        if (w > room - t)
            return {none};
        t += w;
    }}
    text = 4 * cap - t;
    d = (unsigned char *)ids + text;{put_pre}
    for (i = 0; i < n; i += k)
        d += {p}_rrun(s, n, i, &k, d);
    return {nxt}((const unsigned char *)ids + text, t, ids, text / 4, out);
}}
"""


def _replace_growth(norm: _Norm) -> Fraction:
    """Bytes of the Replace / Prepend stage's text per byte of its part at
    most (a part of one byte: its prefix too)."""
    g = max([Fraction(len(dst.encode()), len(chr(c).encode()))
             for c, dst in norm.charmap.items()] + [Fraction(1)])
    return g + len(norm.prefix.encode())


def _replace_regex_c(prefix: str, i: int, content: str, nxt: str) -> str:
    """The stage of the normalizer's *i*-th Replace of a regex (match
    function ``<prefix>_nrx<i>_find``): s[0, n) with each match of
    Oniguruma's find_iter (an empty match right at the end of the last
    match skips a character) replaced by *content*, at the end of the ids
    buffer (sized in a first pass, written in the second), then passed to
    *nxt* with the ids buffer before it; an empty part passed as it is
    (tokenizers does not normalize it).  The scan is serial by nature: a
    match starts where the last one ended (the DFA's states one after the
    other); no data-parallel form exists."""
    p, q = prefix, f"{prefix}_nrx{i}"
    none = f"{p.upper()}_NONE"
    data = content.encode()
    table = _c_bytes(f"{q}_c", data) if data else ""
    put = (f"\n                for (j = 0; j < {len(data)}; j++)\n"
           f"                    d[t++] = {q}_c[j];") if data else ""
    return table + f"""
static size_t {q}_replace(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                         size_t out)
{{
    size_t from, prev, ms, me, j, t = 0, room, text = 0;
    unsigned char *d = NULL;
    bool had;
    int pass;
    if (n == 0)
        return {nxt}(s, n, ids, cap, out);
    if (cap > {none} / 4)
        cap = {none} / 4;
    room = 4 * (cap - out);
    for (pass = 0; pass < 2; pass++) {{
        from = prev = 0;
        had = false;
        while (from <= n && {q}_find((const char *)s, n, from, &ms, &me)) {{
            if (ms == me && had && me == prev) {{
                from += from < n ? {p}_u8len(s[from]) : 1;
                continue;
            }}
            from = me;
            had = true;
            if (d == NULL) {{
                if (ms - prev + {len(data)} > room - t)
                    return {none};
                t += ms - prev + {len(data)};
            }} else {{
                for (j = prev; j < ms; j++)
                    d[t++] = s[j];{put}
            }}
            prev = me;
        }}
        if (d == NULL) {{
            if (n - prev > room - t)
                return {none};
            t += n - prev;
            text = 4 * cap - t;
            d = (unsigned char *)ids + text;
            t = 0;
        }} else {{
            for (j = prev; j < n; j++)
                d[t++] = s[j];
        }}
    }}
    return {nxt}(d, t, ids, text / 4, out);
}}
"""


def _nullable(items: list) -> bool:
    """Whether the parsed regex *items* (emx_regex_cgen's parser) can match
    the empty string; True for what is not known."""
    for op, arg in items:
        if op in (rxp.LITERAL, rxp.IN, rxp.ANY, rxp.CATEGORY):
            return False
        if op == rxp.BRANCH and not any(_nullable(b) for b in arg[1]):
            return False
        if op == rxp.REPEAT and arg[0] > 0 and not _nullable(arg[2]):
            return False
        if op == rxp.FLAGS and not _nullable(arg[2]):
            return False
    return True


@functools.lru_cache(maxsize=1)
def _marks() -> frozenset[int]:
    """The code points StripAccents drops: general category Mn, Mc or Me of
    Unicode 9.0 (``unicode_normalization_alignments``' is_combining_mark)."""
    return frozenset(c for a, b in category_data.MARK for c in range(a, b + 1))


def _strip_c(prefix: str, nxt: str) -> str:
    """The StripAccents stage: s[0, n) without the marks (see
    :func:`_marks`; an invalid byte stays) at the end of the ids buffer,
    then passed to *nxt* with the ids buffer before it; text with no byte
    >= 0xCC (below U+0300, the first mark) passed as it is.  Each byte is
    classified on its own (by the character of the nearest byte at or
    before it that is no continuation byte, at most 3 back: every such byte
    starts a character of the scan), the kept bytes counted (a reduction),
    then compacted (stream compaction)."""
    p = prefix
    none = f"{p.upper()}_NONE"
    marks = {c: 1 for c in _marks()}
    return _nfc._trie(p, "mark", "uint8_t", marks) + f"""
/* Whether StripAccents keeps s[i] (i < n): not a byte of a mark.  Its
 * character starts at the nearest byte at or before it that is no
 * continuation byte, at most 3 back (else s[i] is an invalid byte). */
static bool {p}_strip_keep(const unsigned char *s, size_t n, size_t i)
{{
    size_t j = i, l;
    uint32_t u;
    while (j > 0 && i - j < 3 && (s[j] & 0xC0u) == 0x80u)
        j--;
    u = {p}_cp(s, n, j, &l);
    return u == 0xFFFFFFFFu || j + l <= i
        || {p}_mark_blk[(uint32_t){p}_mark_idx[u >> 7] << 7 | (u & 127u)] == 0;
}}

static size_t {p}_strip(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                        size_t out)
{{
    size_t i, t = 0, text;
    unsigned char *d;
    bool simple = true;
    for (i = 0; i < n; i++)
        simple = (bool)(simple & (s[i] < 0xCC));
    if (simple)
        return {nxt}(s, n, ids, cap, out);
    if (cap > {none} / 4)
        cap = {none} / 4;
    for (i = 0; i < n; i++)
        t += {p}_strip_keep(s, n, i);
    if (4 * (cap - out) < t)
        return {none};
    text = 4 * cap - t;
    d = (unsigned char *)ids + text;
    for (i = 0; i < n; i++)
        if ({p}_strip_keep(s, n, i))
            *d++ = s[i];
    return {nxt}((const unsigned char *)ids + text, t, ids, text / 4, out);
}}
"""


def _replace_regex_growth(regex: str, content: str) -> Fraction:
    """Bytes of a Replace of a regex's text per byte of its part at most: a
    match of a byte at least by the content; else n bytes kept and an
    empty match at each of the n + 1 characters' starts and the end at
    most (n >= 1)."""
    size = len(content.encode())
    if _nullable(rxp.parse(regex, flags=rxp.ONIGURUMA)):
        return Fraction(1 + 2 * size)
    return Fraction(max(size, 1))


def _added_group(prefix: str, name: str, tokens: list[dict]) -> str:
    """Tables of one group of added tokens: sorted by first byte, longest
    first, so the first match at a position is the longest (leftmost-longest
    like the Aho-Corasick automaton of ``tokenizers``)."""
    toks = sorted(
        (t["content"].encode("utf-8"), t["id"], t.get("lstrip", False), t.get("rstrip", False))
        for t in tokens
    )
    toks.sort(key=lambda t: (t[0][0], -len(t[0])))
    blob = b"".join(t[0] for t in toks)
    offsets, pos = [], 0
    for t in toks:
        offsets.append(pos)
        pos += len(t[0])
    first = [0] * 257
    for t in toks:
        first[t[0][0] + 1] += 1
    for i in range(256):
        first[i + 1] += first[i]
    p = f"{prefix}_{name}"
    return "".join([
        _c_bytes(f"{p}_blob", blob),
        _c_array("uint32_t", f"{p}_off", offsets),
        _c_array("uint32_t", f"{p}_len", [len(t[0]) for t in toks]),
        _c_array("uint32_t", f"{p}_id", [t[1] for t in toks]),
        _c_array("uint8_t", f"{p}_strip", [int(t[2]) | int(t[3]) << 1 for t in toks]),
        _c_array("uint32_t", f"{p}_first", first),
        f"static const struct {prefix}_added {p} = {{\n"
        f"    {p}_blob, {p}_off, {p}_len, {p}_id, {p}_strip, {p}_first\n}};\n",
    ])


_RT_BASE = r"""
#define P_NONE ((size_t)-1)
"""

_RT_U8LEN = r"""
/* UTF-8 sequence length from its lead byte (1 for anything invalid). */
static size_t P_u8len(unsigned char c)
{
    return c >= 0xF0 ? 4u : c >= 0xE0 ? 3u : c >= 0xC0 ? 2u : 1u;
}
"""

_RT_DECODE = r"""
/* The code point at s[i], or 0xFFFFFFFF for invalid / truncated UTF-8
 * (also an overlong form, a surrogate or beyond U+10FFFF). */
static uint32_t P_cp(const unsigned char *s, size_t n, size_t i, size_t *len)
{
    size_t k, l = P_u8len(s[i]);
    uint32_t cp;
    *len = 1;
    if (l == 1)
        return s[i] < 0x80 ? s[i] : 0xFFFFFFFFu;
    if (l > n - i || s[i] > 0xF4)
        return 0xFFFFFFFFu;
    cp = s[i] & (0x7Fu >> l);
    for (k = 1; k < l; k++) {
        if ((s[i + k] & 0xC0) != 0x80)
            return 0xFFFFFFFFu;
        cp = cp << 6 | (s[i + k] & 0x3Fu);
    }
    if (cp < (l == 2 ? 0x80u : l == 3 ? 0x800u : 0x10000u) || cp > 0x10FFFFu
        || cp - 0xD800u < 0x800u)
        return 0xFFFFFFFFu;
    *len = l;
    return cp;
}
"""

_RT_ADDED = r"""
/* Rust's char::is_whitespace. */
static bool P_is_ws(uint32_t c)
{
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0
        || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028
        || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

/* The end of the whitespace that starts at s[i]. */
static size_t P_ws_end(const unsigned char *s, size_t n, size_t i)
{
    size_t l;
    while (i < n && P_is_ws(P_cp(s, n, i, &l)))
        i += l;
    return i;
}

/* The start of the whitespace that ends at s[i]. */
static size_t P_ws_start(const unsigned char *s, size_t i)
{
    while (i > 0) {
        size_t j = i - 1, l;
        while (j > 0 && i - j < 4 && (s[j] & 0xC0) == 0x80)
            j--;
        if (!P_is_ws(P_cp(s, i, j, &l)) || j + l != i)
            break;
        i = j;
    }
    return i;
}

/* Added tokens of one group, sorted by first byte, longest first. */
struct P_added {
    const uint8_t *blob;
    const uint32_t *off, *len, *id;
    const uint8_t *strip; /* 1: lstrip, 2: rstrip */
    const uint32_t *first; /* tokens with first byte b: [first[b], first[b+1]) */
};

/* The longest added token at s[pos], or P_NONE.  The positions are scanned
 * one after the other like the Aho-Corasick automaton of tokenizers: a
 * match decides where the next search starts, so this step is serial. */
static size_t P_added_at(const struct P_added *g, const unsigned char *s, size_t n,
                         size_t pos)
{
    uint32_t t, k;
    for (t = g->first[s[pos]]; t < g->first[s[pos] + 1]; t++) {
        uint32_t l = g->len[t];
        bool eq = l <= n - pos;
        for (k = 0; eq && k < l; k++)
            eq = g->blob[g->off[t] + k] == s[pos + k];
        if (eq)
            return t;
    }
    return P_NONE;
}
"""


def _runtime(prefix: str, utf8_splits: bool, added: bool, cp: bool, dec: _Decoder) -> str:
    """The helpers the pipeline and the decoder use (unused static functions
    are errors); *utf8_splits*: a split over characters; *cp*: NFC or BPE
    over characters decode code points."""
    cp = cp or added or dec.byte_fallback
    code = (_RT_BASE + (_RT_U8LEN if utf8_splits or cp else "")
            + (_RT_DECODE if cp else "") + (_RT_ADDED if added else "")
            + (_RT_LOSSY if dec.byte_level else "") + (_RT_RUN if dec.byte_fallback else ""))
    return code.replace("P_NONE", f"{prefix.upper()}_NONE").replace("P_", f"{prefix}_")


def _added_split(prefix: str, name: str, group: str, nxt: str) -> str:
    """Split s[0, n) at the added tokens of *group* like
    ``AddedVocabulary::split_with_indices``; the text between goes to
    *nxt*."""
    return f"""
static size_t {prefix}_{name}(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                         size_t out)
{{
    const struct {prefix}_added *g = &{prefix}_{group};
    size_t pos = 0, start_off = 0;
    while (pos < n) {{
        size_t t = {prefix}_added_at(g, s, n, pos), start, stop;
        if (t == {prefix.upper()}_NONE) {{
            pos++;
            continue;
        }}
        start = pos;
        stop = pos + g->len[t];
        pos = stop;
        if (g->strip[t] & 1) {{
            start = {prefix}_ws_start(s, start);
            if (start < start_off)
                start = start_off;
        }}
        if (g->strip[t] & 2)
            stop = {prefix}_ws_end(s, n, stop);
        if (start_off < start) {{
            out = {nxt}(s + start_off, start - start_off, ids, cap, out);
            if (out == {prefix.upper()}_NONE)
                return out;
        }}
        if (out >= cap)
            return {prefix.upper()}_NONE;
        ids[out++] = g->id[t];
        start_off = stop;
    }}
    if (start_off < n)
        out = {nxt}(s + start_off, n - start_off, ids, cap, out);
    return out;
}}
"""


def _regex_split(prefix: str, name: str, regex_fn: str, level: _Level, nxt: str) -> str:
    """Split s[0, n) at the matches of a regex like ``tokenizers`` (Oniguruma's
    find_iter: an empty match right at the end of the last match skips one
    character); the kept parts go to *nxt*."""
    none = f"{prefix.upper()}_NONE"

    def part(a: str, b: str, keep: bool, ind: str = "        ") -> str:
        if not keep:
            return ""
        return (f"{ind}if ({a} != {b}) {{\n"
                f"{ind}    out = {nxt}(s + {a}, {b} - {a}, ids, cap, out);\n"
                f"{ind}    if (out == {none})\n"
                f"{ind}        return out;\n"
                f"{ind}}}\n")

    tail = part("prev", "n", level.keep_gaps, "    ")
    # An empty match right after the last one skips a character: one byte
    # after ByteLevel.
    step = "1" if level.byte_level else f"from < n ? {prefix}_u8len(s[from]) : 1"
    return f"""
static size_t {prefix}_{name}(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                         size_t out)
{{
    size_t from = 0, prev = 0, ms, me;
    bool had = false;
    while (from <= n && {regex_fn}((const char *)s, n, from, &ms, &me)) {{
        if (ms == me && had && me == prev) {{
            from += {step};
            continue;
        }}
        from = me;
        had = true;
{part("prev", "ms", level.keep_gaps)}{part("ms", "me", level.keep_matches)}        prev = me;
    }}
{tail}    return out;
}}
"""


def _merges(prefix: str, model: dict, vocab: dict[str, int]) -> list[str]:
    """The merge tables, the merge lookup and the merge rounds of BPE."""
    merges: dict[tuple[int, int], tuple[int, int]] = {}
    for rank, m in enumerate(model["merges"]):
        a, b = m.split(" ") if isinstance(m, str) else m
        if a not in vocab or b not in vocab or a + b not in vocab:
            raise UnsupportedError("merge of a token not in the vocabulary")
        merges[(vocab[a], vocab[b])] = (rank, vocab[a + b])  # the last one wins
    keys = sorted(merges)
    p = prefix
    up = prefix.upper()
    return [
        f"#define {up}_NMERGES {len(keys)}u\n",
        _c_array("uint64_t", f"{p}_mkey", [f"{(a << 32) | b}u" for a, b in keys], per_line=6),
        # One entry more: the rank / new id of "no merge".
        _c_array("uint32_t", f"{p}_mrank", [merges[k][0] for k in keys] + ["0xFFFFFFFFu"]),
        _c_array("uint32_t", f"{p}_mnew", [merges[k][1] for k in keys] + [0]),
        f"""
/* The index of merge (l, r) in the sorted keys, {up}_NMERGES when there is
 * none: a branchless binary search with a trip count fixed by the table. */
static uint32_t {p}_merge(uint32_t l, uint32_t r)
{{
    uint64_t key = (uint64_t)l << 32 | r;
    uint32_t base = 0, len = {up}_NMERGES;
    if (len == 0)
        return {up}_NMERGES;
    while (len > 1) {{
        uint32_t half = len / 2;
        base = {p}_mkey[base + half] <= key ? base + half : base;
        len -= half;
    }}
    return {p}_mkey[base] == key ? base : {up}_NMERGES;
}}

/* The merges of BPE over the symbols a[0, m), in place; returns their new
 * number.  In rounds: the minimum rank over all adjacent pairs (a
 * reduction), then every occurrence of that pair merged from left to right
 * (a compaction).  A round stops early where a merge makes a pair of lower
 * rank, so the result is the one of tokenizers' priority queue (lowest
 * rank, then leftmost). */
static size_t {p}_bpe(uint32_t *a, size_t m)
{{
    size_t i;
    while (m > 1) {{
        uint32_t best = {up}_NMERGES, rank = 0xFFFFFFFFu, x, y, z;
        size_t j = 0;
        bool stop = false;
        for (i = 0; i + 1 < m; i++) {{
            uint32_t k = {p}_merge(a[i], a[i + 1]);
            if ({p}_mrank[k] < rank) {{
                rank = {p}_mrank[k];
                best = k;
            }}
        }}
        if (best == {up}_NMERGES)
            break;
        x = (uint32_t)({p}_mkey[best] >> 32);
        y = (uint32_t){p}_mkey[best];
        z = {p}_mnew[best];
        for (i = 0; i < m; i++) {{
            if (!stop && i + 1 < m && a[i] == x && a[i + 1] == y) {{
                a[j++] = z;
                i++;
                if (j >= 2 && {p}_mrank[{p}_merge(a[j - 2], z)] < rank)
                    stop = true;
                if (i + 1 < m && {p}_mrank[{p}_merge(z, a[i + 1])] < rank)
                    stop = true;
            }} else {{
                a[j++] = a[i];
            }}
        }}
        m = j;
    }}
    return m;
}}
""",
    ]


def _bpe(prefix: str, model: dict, vocab: dict[str, int]) -> str:
    """Byte-level BPE tables and the word function."""
    b2u = bytes_to_unicode()
    u2b = {c: b for b, c in b2u.items()}
    # A byte without a token is dropped (tokenizers without unk_token);
    # most of them never occur in UTF-8 (0xC0, 0xC1, 0xF5-0xFF).
    byte_id = [vocab.get(b2u[b], "0xFFFFFFFFu") for b in range(256)]
    if "0xFFFFFFFFu" in byte_id and model.get("unk_token") is not None:
        raise UnsupportedError("byte-level vocabulary without all 256 bytes, with unk_token")
    p = prefix
    up = prefix.upper()
    parts = [_c_array("uint32_t", f"{p}_byte_id", byte_id, per_line=16),
             *_merges(prefix, model, vocab)]
    ignore = bool(model.get("ignore_merges"))
    if ignore:
        words = []
        for token, tid in vocab.items():
            if all(c in u2b for c in token):
                words.append((bytes(u2b[c] for c in token), tid))
        words.sort()
        blob = b"".join(w for w, _ in words)
        offs, pos = [], 0
        for w, _ in words:
            offs.append(pos)
            pos += len(w)
        offs.append(pos)
        parts += [
            f"#define {up}_NWORDS {len(words)}u\n",
            _c_bytes(f"{p}_wblob", blob),
            _c_array("uint32_t", f"{p}_woff", offs),
            _c_array("uint32_t", f"{p}_wid", [tid for _, tid in words]),
        ]
        parts.append(f"""
/* -1, 0, 1: the token w (vocabulary order) against s[0, n). */
static int {p}_wcmp(uint32_t w, const unsigned char *s, size_t n)
{{
    uint32_t a = {p}_woff[w], l = {p}_woff[w + 1] - a, k;
    for (k = 0; k < l && k < n; k++)
        if ({p}_wblob[a + k] != s[k])
            return {p}_wblob[a + k] < s[k] ? -1 : 1;
    return l < n ? -1 : l > n ? 1 : 0;
}}

/* ignore_merges: the id of the word if it is a token, else (uint32_t)-1. */
static uint32_t {p}_word_id(const unsigned char *s, size_t n)
{{
    uint32_t base = 0, len = {up}_NWORDS;
    if (len == 0)
        return 0xFFFFFFFFu;
    while (len > 1) {{
        uint32_t half = len / 2;
        base = {p}_wcmp(base + half, s, n) <= 0 ? base + half : base;
        len -= half;
    }}
    return {p}_wcmp(base, s, n) == 0 ? {p}_wid[base] : 0xFFFFFFFFu;
}}
""")
    lookup = ""
    if ignore:
        lookup = f"""    {{
        uint32_t w = {p}_word_id(s, n);
        if (w != 0xFFFFFFFFu) {{
            ids[out] = w;
            return out + 1;
        }}
    }}
"""
    parts.append(f"""
/* Byte-level BPE of one pre-token s[0, n), in place in ids[out, out + n). */
static size_t {p}_word(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                       size_t out)
{{
    uint32_t *a = ids + out;
    size_t m, i;
    if (n > cap - out)
        return {up}_NONE;
{lookup}    for (i = 0, m = 0; i < n; i++) {{ /* bytes without a token dropped */
        a[m] = {p}_byte_id[s[i]];
        m += a[m] != 0xFFFFFFFFu;
    }}
    return out + {p}_bpe(a, m);
}}
""")
    return "".join(parts)


def _char_ids(model: dict, vocab: dict[str, int], text: str) -> int:
    """The most symbols the characters of *text* become before the merges."""
    fallback = model.get("byte_fallback")
    return sum(1 if c in vocab else len(c.encode()) if fallback else 1 for c in text)


def _char_bound(model: dict, vocab: dict[str, int], norm: _Norm) -> int:
    """Symbols per input byte (a segment has at least one byte, so the
    prefix of the segments counts per byte as well)."""
    per_byte = max([1] + [-(-_char_ids(model, vocab, dst) // len(chr(c).encode()))
                          for c, dst in norm.charmap.items()])
    return per_byte + _char_ids(model, vocab, norm.prefix + norm.meta)


def _vocab_trie(prefix: str, vocab: dict[str, int]) -> tuple[str, list[dict[int, int]],
                                                                list[int], dict[int, int]]:
    """The vocabulary as a byte trie (``P_wfirst``, ``P_web``, ``P_wtid``)
    and ``P_wedge``; also the trie's children, BFS order and the map of a
    node to its BFS number.  The nodes in BFS order: node v's edges are e
    in [first[v], first[v + 1]) sorted by byte eb[e], edge e leads to node
    e + 1; tid[v]: the id + 1 of the token ending at v, 0 for none."""
    p, up = prefix, prefix.upper()
    children: list[dict[int, int]] = [{}]
    ends: dict[int, int] = {}
    for token, i in vocab.items():
        v = 0
        for b in token.encode("utf-8"):
            if b not in children[v]:
                children[v][b] = len(children)
                children.append({})
            v = children[v][b]
        ends[v] = i
    order, remap = [0], {0: 0}
    first, eb = [], []
    for v in order:  # grows while walked: BFS
        first.append(len(eb))
        for b in sorted(children[v]):
            eb.append(b)
            remap[children[v][b]] = len(order)
            order.append(children[v][b])
    first.append(len(eb))
    tid = [ends[v] + 1 if v in ends else 0 for v in order]
    code = f"""{_c_array("uint32_t", f"{p}_wfirst", first)}
{_c_bytes(f"{p}_web", bytes(eb))}
{_c_array("uint32_t", f"{p}_wtid", tid)}
/* The edge of trie node v for byte b, or {up}_NONE. */
static size_t {p}_wedge(uint32_t v, unsigned char b)
{{
    size_t lo = {p}_wfirst[v], hi = {p}_wfirst[v + 1];
    while (lo < hi) {{ /* binary search: serial by nature, log2(256) steps at most */
        size_t mid = lo + (hi - lo) / 2;
        if ({p}_web[mid] < b)
            lo = mid + 1;
        else
            hi = mid;
    }}
    return lo < {p}_wfirst[v + 1] && {p}_web[lo] == b ? lo : {up}_NONE;
}}
"""
    return code, children, order, remap


def _wordpiece(prefix: str, model: dict, vocab: dict[str, int]) -> str:
    """WordPiece (BERT): the vocabulary as a byte trie and the word function
    of tokenizers' WordPiece::tokenize (greedy longest match from the left,
    the continuing subword prefix in front of every piece after the first;
    a word without a match or of more than max_input_chars_per_word
    characters is the unknown token)."""
    p, up = prefix, prefix.upper()
    trie, children, order, remap = _vocab_trie(p, vocab)
    cont = 0
    for b in model.get("continuing_subword_prefix", "##").encode("utf-8"):
        nxt = children[order[cont]].get(b)
        if nxt is None:
            cont = None
            break
        cont = remap[nxt]
    unk = vocab[model["unk_token"]]
    max_chars = model.get("max_input_chars_per_word", 100)
    no_cont = "" if cont is not None else (
        "\n    /* No token starts with the prefix: no continuation matches. */")
    start = f"start == 0 ? 0u : {cont}u" if cont is not None else "0u"
    loop = "while (start < n && ok" + (")" if cont is not None else " && start == 0)")
    return f"""{trie}
/* WordPiece over one pre-token s[0, n) into ids[out, cap) like tokenizers'
 * WordPiece::tokenize: the longest token from the start, then the longest
 * one of the prefix and the rest, and so on; when no token matches, or the
 * word has more than {max_chars} characters, the whole word is the unknown
 * token.  The pieces depend on the ones before, so this is serial. */
static size_t {p}_word(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                       size_t out)
{{
    size_t i, chars = 0, start = 0, m = out;
    bool ok = true;{no_cont}
    for (i = 0; i < n; i++) /* the characters: their lead bytes */
        chars += (s[i] & 0xC0u) != 0x80u;
    ok = chars <= {max_chars}u;
    {loop} {{
        uint32_t v = {start}, id = 0;
        size_t end = start, k;
        for (k = start; k < n; k++) {{
            size_t e = {p}_wedge(v, s[k]);
            if (e == {up}_NONE)
                break;
            v = (uint32_t)e + 1u;
            if ({p}_wtid[v] != 0) {{
                end = k + 1;
                id = {p}_wtid[v] - 1u;
            }}
        }}
        if (end == start) {{
            ok = false;
            break;
        }}
        if (m >= cap)
            return {up}_NONE;
        ids[m++] = id;
        start = end;
    }}
    if (ok && start < n)
        ok = false;
    if (ok)
        return m;
    if (out >= cap)
        return {up}_NONE;
    ids[out] = {unk}u;
    return out + 1;
}}
"""


# tokenizers' Unigram: an unknown character scores the lowest score less this.
_UNK_PENALTY = 10.0


def _unigram_vocab(tok: dict) -> dict:
    """*tok* with the Unigram vocabulary (a list of [piece, score]) as the
    map of a piece to its id, the scores in ``model["scores"]``; a model
    without "type" (as in t5-base) is Unigram by its list of pieces, as
    tokenizers deserializes an untagged model."""
    model = tok["model"]
    if model.get("type", "Unigram" if isinstance(model.get("vocab"), list) else None) != (
            "Unigram"):
        return tok
    pieces = [piece for piece, _ in model["vocab"]]
    vocab = {piece: i for i, piece in enumerate(pieces)}
    if len(vocab) != len(pieces):
        # (tokenizers' id of a piece is its last one; of an id its own)
        raise UnsupportedError("Unigram with a token twice")
    if not all(math.isfinite(float(score)) for _, score in model["vocab"]):
        raise UnsupportedError("Unigram score not finite")  # (no C literal)
    return {**tok, "model": {**model, "type": "Unigram", "vocab": vocab,
                             "scores": [float(score) for _, score in model["vocab"]]}}


def _unigram(prefix: str, model: dict, vocab: dict[str, int]) -> str:
    """Unigram (SentencePiece): the vocabulary as a byte trie, the scores,
    and the word function of tokenizers' Unigram::encode_optimized and
    tokenize (the best path by the sum of the scores, f64 as in Rust)."""
    p, up = prefix, prefix.upper()
    trie, *_ = _vocab_trie(p, vocab)
    scores = model["scores"]
    unk = model["unk_id"]
    unk_score = min(scores) - _UNK_PENALTY
    fallback = bool(model.get("byte_fallback"))
    fb = [vocab.get(f"<0x{b:02X}>", "0xFFFFFFFFu") for b in range(256)]
    parts = [f"""
/* The scores and their sums as Rust's f64: IEEE binary64, evaluated
 * without extra precision (the ties of the best path depend on it). */
#if DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || FLT_EVAL_METHOD != 0
#error "Unigram needs double as IEEE binary64 without excess precision"
#endif
typedef char {p}_dsize[sizeof(double) == 2 * sizeof(uint32_t) ? 1 : -1];
""", trie, _c_array("double", f"{p}_uscore", [float.hex(x) for x in scores],
                            per_line=4)]
    if fallback:
        parts.append(_c_array("uint32_t", f"{p}_fb", fb, per_line=16))
        unknown = f"""    for (k = 0; k < n && fb; k++)
        fb = {p}_fb[s[k]] != 0xFFFFFFFFu;
    if (fb) {{ /* byte_fallback: every byte has its token */
        for (k = 0; k < n; k++)
            a[m++] = {p}_fb[s[k]];
        return m;
    }}
"""
        decl = "\n    size_t k;\n    bool fb = true;"
    else:
        unknown, decl = "", ""
    parts.append(f"""
/* A score in two ids of the workspace (a union: no aliasing). */
typedef union {{
    double d;
    uint32_t w[2];
}} {p}_uw;

static double {p}_uget(const uint32_t *w)
{{
    {p}_uw x;
    x.w[0] = w[0];
    x.w[1] = w[1];
    return x.d;
}}

/* Position e (after s[0, e)), entry a[3e - 3, 3e): its best score and
 * where its last piece starts; set when unset or better. */
static void {p}_urelax(uint32_t *a, size_t e, size_t start, double score)
{{
    uint32_t *w = a + 3 * e - 3;
    if (w[2] == 0xFFFFFFFFu || score > {p}_uget(w)) {{
        {p}_uw x;
        x.d = score;
        w[0] = x.w[0];
        w[1] = x.w[1];
        w[2] = (uint32_t)start;
    }}
}}

/* 1 + the id of the token s[0, n), 0 for none. */
static uint32_t {p}_ulookup(const unsigned char *s, size_t n)
{{
    uint32_t v = 0;
    size_t k;
    for (k = 0; k < n; k++) {{
        size_t e = {p}_wedge(v, s[k]);
        if (e == {up}_NONE)
            return 0;
        v = (uint32_t)e + 1u;
    }}
    return {p}_wtid[v];
}}

/* The ids of the unknown piece s[0, n) (fused) appended to a[0, m): its
 * token, else its bytes' tokens, else the unknown token. */
static size_t {p}_uunk(const unsigned char *s, size_t n, uint32_t *a, size_t m)
{{
    uint32_t id = {p}_ulookup(s, n);{decl}
    if (id != 0) {{
        a[m++] = id - 1u;
        return m;
    }}
{unknown}    a[m++] = {unk}u;
    return m;
}}

/* Unigram over one pre-token s[0, n) into ids[out, cap) like tokenizers'
 * Unigram::encode_optimized: the lattice in the workspace, entry e
 * (1 <= e <= n) at ids[out + 3e - 3, out + 3e): the best score of s[0, e)
 * and the start of its last piece; from each character start every token
 * there, or an unknown character (score {unk_score!r}) where no token is
 * the character alone; a later path only replaces a better one.  Then the
 * best path from the end, its links turned forward in place, and the
 * pieces from the start: the ids overwrite entries already read (id k
 * covers byte k at least).  Pieces without a token or of the unknown token
 * fuse.  Each step reads the ones before: serial. */
static size_t {p}_word(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                       size_t out)
{{
    uint32_t *a = ids + out;
    size_t i, j, l, first = 0, run = {up}_NONE, m = 0;
    if (n == 0)
        return out;
    if (n > (cap - out) / 3 || n >= 0xFFFFFFFFu) /* (a start is an id) */
        return {up}_NONE;
    for (i = 1; i <= n; i++)
        a[3 * i - 1] = 0xFFFFFFFFu;
    for (i = 0; i < n; i += l) {{
        double here = i == 0 ? 0.0 : {p}_uget(a + 3 * i - 3);
        uint32_t v = 0;
        bool single = false;
        size_t k;
        (void){p}_cp(s, n, i, &l); /* l: the character's length (1: invalid) */
        for (k = i; k < n; k++) {{
            size_t e = {p}_wedge(v, s[k]);
            if (e == {up}_NONE)
                break;
            v = (uint32_t)e + 1u;
            if ({p}_wtid[v] != 0) {{
                {p}_urelax(a, k + 1, i, here + {p}_uscore[{p}_wtid[v] - 1u]);
                single = single || k + 1 - i == l;
            }}
        }}
        if (!single)
            {p}_urelax(a, i + l, i, here + {float.hex(unk_score)}); /* {unk_score!r} */
    }}
    for (i = n, j = a[3 * n - 1]; i > 0;) {{ /* the links forward */
        size_t before = j > 0 ? a[3 * j - 1] : 0;
        if (j == 0)
            first = i;
        else
            a[3 * j - 1] = (uint32_t)i;
        i = j;
        j = before;
    }}
    for (i = 0; i < n; i = j) {{
        uint32_t id;
        j = i == 0 ? first : a[3 * i - 1];
        id = {p}_ulookup(s + i, j - i);
        if (id == 0 || id - 1u == {unk}u) {{
            run = run == {up}_NONE ? i : run;
            continue;
        }}
        if (run != {up}_NONE)
            m = {p}_uunk(s + run, i - run, a, m);
        run = {up}_NONE;
        a[m++] = id - 1u;
    }}
    if (run != {up}_NONE)
        m = {p}_uunk(s + run, n - run, a, m);
    return out + m;
}}
""")
    return "".join(parts)


def _char_bpe(prefix: str, model: dict, vocab: dict[str, int], norm: _Norm,
              before: int) -> str:
    """BPE over characters (Llama-2 / SentencePiece style) with the
    Replace / Prepend normalizer or Metaspace: tables and the word function;
    *before*: the number of special ids in front of the text."""
    p = prefix
    up = prefix.upper()
    chars = {ord(t): i + 1 for t, i in vocab.items() if len(t) == 1}  # 0: none
    fallback = bool(model.get("byte_fallback"))
    fb = [vocab.get(f"<0x{b:02X}>", "0xFFFFFFFFu") for b in range(256)]
    unk = model.get("unk_token")
    parts = [_nfc._trie(p, "cid", "uint32_t", chars)]
    if fallback:
        parts.append(_c_array("uint32_t", f"{p}_fb", fb, per_line=16))
    pmap = sorted(norm.charmap.items())
    blob = (b"".join(dst.encode() for _, dst in pmap) + norm.prefix.encode()
            + norm.meta.encode())
    offs = [0]
    for _, dst in pmap:
        offs.append(offs[-1] + len(dst.encode()))
    if blob:
        parts.append(_c_bytes(f"{p}_nblob", blob))
    if pmap:
        parts += [
            f"#define {up}_NMAP {len(pmap)}u\n",
            _c_array("uint32_t", f"{p}_mapc", [f"0x{c:X}u" for c, _ in pmap]),
            _c_array("uint32_t", f"{p}_mapo", offs),
        ]
    parts += _merges(prefix, model, vocab)

    def push(x: str, indent: str) -> str:
        return (f"{indent}if (m >= room)\n{indent}    return {up}_NONE;\n"
                f"{indent}a[m++] = {x};\n")

    body = f"""    uint32_t id = c < 0x110000u
        ? {p}_cid_blk[(uint32_t){p}_cid_idx[c >> 7] << 7 | (c & 127u)] : 0;
"""
    if fallback:
        body += f"""    bool fb = id == 0;
    size_t k;
    for (k = 0; k < l; k++)
        fb = fb && {p}_fb[u[k]] != 0xFFFFFFFFu;
"""
    body += """    if (id != 0) {
"""
    if unk is not None:
        body += "        if (*pend) {\n" + push(f"{vocab[unk]}u", "            ") + \
            "            *pend = false;\n        }\n"
    body += push("id - 1", "        ") + "    }"
    if fallback:
        body += " else if (fb) {\n        for (k = 0; k < l; k++) {\n" + \
            push(f"{p}_fb[u[k]]", "            ") + "        }\n    }"
    if unk is not None:
        body += " else {\n"
        if not model.get("fuse_unk"):
            body += "        if (*pend) {\n" + push(f"{vocab[unk]}u", "            ") + \
                "        }\n"
        body += "        *pend = true;\n    }"
    else:
        body += " /* else: a character without a token is dropped */"
    unused = "" if unk is not None else "    (void)pend;\n"
    unused += "" if fallback else "    (void)u;\n    (void)l;\n"
    parts.append(f"""
/* Append the symbol(s) of character c (UTF-8 u[0, l), or one invalid byte
 * with c >= 0x110000) to a[0, m) like tokenizers' BPE::merge_word: its
 * token, else its bytes as <0xXX> tokens (byte_fallback), else the unknown
 * token (pending in *pend: consecutive ones fuse with fuse_unk; byte
 * fallback tokens do not end a pending one).  Returns the new m. */
static size_t {p}_sym(uint32_t c, const unsigned char *u, size_t l, uint32_t *a, size_t m,
                      size_t room, bool *pend)
{{
{unused}{body}
    return m;
}}
""")
    if blob:
        parts.append(f"""
/* The symbols of the valid UTF-8 string u[0, n) appended to a[0, m). */
static size_t {p}_syms(const unsigned char *u, size_t n, uint32_t *a, size_t m, size_t room,
                       bool *pend)
{{
    size_t i, l;
    for (i = 0; i < n && m != {up}_NONE; i += l) {{
        uint32_t c = {p}_cp(u, n, i, &l); /* sets l before the call reads it */
        m = {p}_sym(c, u + i, l, a, m, room, pend);
    }}
    return m;
}}
""")
    pre = len(norm.prefix.encode())
    lines = ["    uint32_t *a = ids + out;",
             "    size_t room = cap - out, m = 0, i, l;",
             "    bool pend = false;"]
    if pre:
        lines += [f"    m = {p}_syms({p}_nblob + {offs[-1]}u, {pre}u, a, m, room, &pend);"
                  " /* Prepend */"]
    if norm.meta:
        # Metaspace prepends the replacement unless the segment starts with
        # it after the space replacement (with prepend_scheme first: only to
        # the segment at the start of the text, the one that finds just the
        # post-processor's leading ids in front of it; every later segment
        # follows an added token).
        starts = sorted({ord(norm.meta)} | {c for c, d in norm.charmap.items()
                                            if d.startswith(norm.meta)})
        cond = " && ".join(f"c0 != 0x{c:X}u" for c in starts)
        first = f" && out == {before}u" if norm.meta_first else ""
        lines += ["    /* Metaspace: the replacement in front unless the segment starts with it"
                  + (";\n     * only at the start of the text: the segment there finds just the\n"
                     "     * post-processor's leading ids in front of it, every later one\n"
                     "     * follows an added token */" if norm.meta_first else ". */"),
                  "    if (n > 0) {",
                  "        size_t l0;",
                  f"        uint32_t c0 = {p}_cp(s, n, 0, &l0);",
                  f"        if ({cond}{first})",
                  f"            m = {p}_syms({p}_nblob + {offs[-1] + pre}u,"
                  f" {len(norm.meta.encode())}u, a, m, room, &pend);",
                  "    }"]
    lines += [f"    for (i = 0; i < n && m != {up}_NONE; i += l) {{",
              f"        uint32_t c = {p}_cp(s, n, i, &l);"]
    if pmap:
        lines += [f"        uint32_t k, hit = {up}_NMAP;",
                  f"        for (k = 0; k < {up}_NMAP; k++) /* Replace */",
                  f"            hit = {p}_mapc[k] == c ? k : hit;",
                  f"        if (hit != {up}_NMAP)",
                  f"            m = {p}_syms({p}_nblob + {p}_mapo[hit],"
                  f" {p}_mapo[hit + 1] - {p}_mapo[hit], a, m,",
                  "                        room, &pend);",
                  "        else",
                  f"            m = {p}_sym(c, s + i, l, a, m, room, &pend);"]
    else:
        lines += [f"        m = {p}_sym(c, s + i, l, a, m, room, &pend);"]
    lines += ["    }",
              f"    if (m == {up}_NONE)",
              "        return m;"]
    if unk is not None:
        lines += ["    if (pend) {", push(f"{vocab[unk]}u", "        ").rstrip("\n"), "    }"]
    lines += [f"    return out + {p}_bpe(a, m);"]
    nl = "\n"
    parts.append(f"""
/* BPE over the characters of one pre-token s[0, n) (normalized here: the
 * Replace map and the Prepend prefix), in place in ids[out, cap).  The
 * symbols are appended one character after the other: how many a character
 * becomes and whether an unknown one fuses depends on the ones before, so
 * this step is serial. */
static size_t {p}_word(const unsigned char *s, size_t n, uint32_t *ids, size_t cap,
                       size_t out)
{{
{nl.join(lines)}
}}
""")
    return "".join(parts)


# --- Decoder ---------------------------------------------------------------


@dataclass
class _Decoder:
    """The decoder: *byte_level* (ByteLevel), else the String *replace*s of
    every token, *byte_fallback* (runs of <0xHH> tokens), *fb_map* (the
    Replaces after ByteFallback: of a character by a string not longer, of
    every token and a run's text) and *strip* (the content and count of
    Strip after Fuse, at the start of the text); *sep* joins the tokens
    (" " without a decoder); *wordpiece* and *meta* (the Metaspace
    replacement) as below."""

    byte_level: bool = False
    replace: list[tuple[str, str]] = field(default_factory=list)
    byte_fallback: bool = False
    fb_map: dict[str, str] = field(default_factory=dict)
    strip: tuple[str, int] | None = None
    sep: str = ""
    cleanup: bool = False  # transformers' clean_up_tokenization after decode
    # WordPiece: its prefix (a token after the first: without it, else
    # after " ") and its own clean-up (per token).
    wordpiece: tuple[str, bool] | None = None
    # Metaspace (unless prepend_scheme never): its replacement, which the
    # first token drops (the others: " ", a Replace).
    meta: str | None = None


# transformers' clean_up_tokenization: these rewrites, each in turn over the
# whole text (str.replace).
CLEANUP = [(" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"),
           (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re")]
_FORCE_BPE = "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"


def cleanup(tok: dict, config: dict | None, clean_up_bpe: bool = False) -> bool:
    """Whether ``decode`` of transformers (5) cleans up the text: the config
    asks for it (``clean_up_tokenization_spaces``), and the model is not BPE
    or the clean-up is forced for BPE (*clean_up_bpe* or the config's
    ``clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output``;
    transformers 4 cleaned up BPE as well).  Without the key, the base
    class's default, False; some tokenizer classes default to True
    (BertTokenizer): to settle with WordPiece support."""
    config = config or {}
    if config.get("clean_up_tokenization_spaces") is not True:
        return False
    model = tok["model"]
    bpe = model.get("type", "BPE" if "merges" in model else None) == "BPE"
    return not bpe or clean_up_bpe or config.get(_FORCE_BPE) is True


def _cleanup_c(prefix: str) -> str:
    """``<prefix>_clean``: :data:`CLEANUP` over text[0, n) in place."""
    pats = ", ".join(json.dumps(a) for a, _ in CLEANUP)
    reps = ", ".join(json.dumps(b) for _, b in CLEANUP)
    width = max(len(a) for a, _ in CLEANUP) + 1
    plen = ", ".join(str(len(a)) for a, _ in CLEANUP)
    rlen = ", ".join(str(len(b)) for _, b in CLEANUP)
    return f"""
/* transformers' clean_up_tokenization: each rewrite in turn over the whole
 * text, left to right, a match not rescanned (Python's str.replace; the
 * patterns are ASCII, so bytes match as code points).  In place: the text
 * only shrinks.  Serial: each rewrite compacts the text, a match depends on
 * where the last one ended. */
static const char {prefix}_cpat[{len(CLEANUP)}][{width}] = {{{pats}}};
static const char {prefix}_crep[{len(CLEANUP)}][{width}] = {{{reps}}};
static const uint8_t {prefix}_cplen[{len(CLEANUP)}] = {{{plen}}};
static const uint8_t {prefix}_crlen[{len(CLEANUP)}] = {{{rlen}}};

static size_t {prefix}_clean(unsigned char *t, size_t n)
{{
    size_t r, i, j, k;
    for (r = 0; r < {len(CLEANUP)}; r++) {{
        size_t m = {prefix}_cplen[r];
        for (i = j = 0; i < n;) {{
            for (k = 0; k < m && i + k < n && t[i + k] == (unsigned char){prefix}_cpat[r][k]; k++)
                ;
            if (k < m) {{
                t[j++] = t[i++];
                continue;
            }}
            for (k = 0; k < {prefix}_crlen[r]; k++)
                t[j + k] = (unsigned char){prefix}_crep[r][k];
            j += {prefix}_crlen[r];
            i += m;
        }}
        n = j;
    }}
    return n;
}}
"""


def _parsed(regex: str) -> list:
    """*regex* parsed (Oniguruma), or [] when emx_regex_cgen's parser does
    not read it (a decoder's regex is analysed only: refused then)."""
    try:
        return rxp.parse(regex, flags=rxp.ONIGURUMA)
    except emx_regex_cgen.PatternError:
        return []


def _literal(pattern: dict) -> str | None:
    """The string a Replace's pattern matches: a String, or a Regex of
    literal characters only (its matches those of the string); else None."""
    if "String" in pattern:
        return pattern["String"]
    items = _parsed(pattern["Regex"])
    if not items or any(op != rxp.LITERAL for op, _ in items):
        return None
    return "".join(chr(c) for _, c in items)


def _start_char(pattern: dict) -> str | None:
    """The character a Replace's Regex matches only at the start of the
    text: ``\\A`` or ``(?<!\\n)^`` (Oniguruma's ^ is also after a "\\n")
    and one literal character; else None."""
    if "Regex" not in pattern:
        return None
    items = _parsed(pattern["Regex"])
    start = [(rxp.AT, rxp.AT_BEGINNING_STRING)]
    line = [(rxp.LOOKBEHIND, (True, [(rxp.LITERAL, 10)])), (rxp.AT, rxp.AT_BEGINNING_LINE_ONIG)]
    for head in (start, line):
        if (len(items) == len(head) + 1 and items[:-1] == head
                and items[-1][0] == rxp.LITERAL):
            return chr(items[-1][1])
    return None


def _decoder(node: dict | None) -> _Decoder:
    """The decoders this generator supports: none, ByteLevel, WordPiece,
    Metaspace (alone: the replacement is " ", the first token drops it
    unless prepend_scheme never), or a Sequence of Replaces, ByteFallback,
    Fuse and Strip in that order (the SentencePiece chain): a Replace of a
    string (or a regex of literal characters), after ByteFallback of a
    character by a string not longer; after Fuse only of a character at the
    start of the text by nothing (as Strip); Strip only after Fuse and only
    at the start."""
    if node is None:
        return _Decoder(sep=" ")
    if node["type"] == "ByteLevel":
        return _Decoder(byte_level=True)
    if node["type"] == "WordPiece":
        return _Decoder(wordpiece=(node.get("prefix", "##"), node.get("cleanup", True)))
    if node["type"] == "Metaspace":
        rep = node["replacement"]
        scheme = _prepend_scheme(node)
        return _Decoder(replace=[(rep, " ")], meta=None if scheme == "never" else rep)
    dec, fused, stage = _Decoder(), False, 0
    order = {"Replace": 0, "ByteFallback": 1, "Fuse": 2, "Strip": 3}
    for d in node.get("decoders", []) if node["type"] == "Sequence" else [node]:
        kind = d["type"]
        if kind == "Replace" and dec.strip is None:
            _decoder_replace(dec, d, fused)
            continue
        if kind not in order or order[kind] < stage or dec.strip is not None:
            raise UnsupportedError(f"decoder {kind}" if kind not in order
                                   else f"decoder {node['type']} order")
        stage = order[kind]
        if kind == "ByteFallback":
            dec.byte_fallback = True
        elif kind == "Fuse":
            fused = True
        elif not fused or d["stop"]:
            # Without Fuse, Strip cuts every token; stop cuts the end.
            raise UnsupportedError("decoder Strip without Fuse or at the end")
        elif len(d["content"]) != 1:
            raise UnsupportedError("decoder Strip of no single character")
        else:
            dec.strip = _strip(d["content"], d["start"])
    return dec


def _strip(content: str, count: int) -> tuple[str, int]:
    """Strip of up to *count* leading *content* at the start of the text."""
    if content == "\ufffd":
        # DecodeStream's windows start with an invalid byte's U+FFFD, which
        # the strip would drop: the stream differs.
        raise UnsupportedError("decoder Strip of U+FFFD")
    return content, count


def _decoder_replace(dec: _Decoder, d: dict, fused: bool) -> None:
    """Add the Replace decoder *d* to *dec* (after Fuse if *fused*)."""
    src, dst = _literal(d["pattern"]), d["content"]
    if fused:
        # The whole text: a character at its start removed is Strip's.
        c = _start_char(d["pattern"])
        if c is None or dst:
            raise UnsupportedError("decoder Replace after Fuse (but of a character at the start"
                                   " by nothing)")
        dec.strip = _strip(c, 1)
    elif src is None:
        raise UnsupportedError("decoder Replace with a regex")
    elif not dec.byte_fallback:
        dec.replace.append((src, dst))
    elif src == "\ufffd":
        # DecodeStream's windows lose the U+FFFD of an invalid byte: the
        # stream differs.
        raise UnsupportedError("decoder Replace after ByteFallback of U+FFFD")
    elif len(src) != 1 or len(dst.encode()) > len(src.encode()):
        # A run's text is rewritten in place (a character matches a whole
        # one: a run is UTF-8, U+FFFD where invalid).
        raise UnsupportedError("decoder Replace after ByteFallback (but of a character by a"
                               " string not longer)")
    else:
        # In turn: the earlier replacements are replaced as well.
        dec.fb_map = {c: t.replace(src, dst) for c, t in dec.fb_map.items()}
        dec.fb_map.setdefault(src, dst)


def _run_map_c(prefix: str, fb_map: dict[str, str]) -> str:
    """``<prefix>_run_map``: a run of <0xHH> tokens ended (``_run_end``),
    then each character of *fb_map* in its text t[st, w) by its string (not
    longer: in place, left to right).  A key is a whole character: in UTF-8
    no character starts inside another.  Serial: each character starts where
    the last one ended, the text shrinks behind it."""
    p, none = prefix, f"{prefix.upper()}_NONE"
    items = sorted(fb_map.items())
    keys = [k.encode() for k, _ in items]
    vals = [v.encode() for _, v in items]
    koff, voff = [0], [0]
    for k, v in zip(keys, vals):
        koff.append(koff[-1] + len(k))
        voff.append(voff[-1] + len(v))
    put = (f"        for (m = {p}_fbvoff[k]; m < {p}_fbvoff[k + 1]; m++)\n"
           f"            t[j++] = {p}_fbval[m];\n") if any(vals) else ""
    voffs = [_c_array("uint32_t", f"{p}_fbvoff", voff)] if any(vals) else []
    return "".join([
        _c_bytes(f"{p}_fbkey", b"".join(keys)),
        _c_bytes(f"{p}_fbval", b"".join(vals)) if any(vals) else "",
        _c_array("uint32_t", f"{p}_fbkoff", koff), *voffs,
    ]) + f"""
static size_t {p}_run_map(unsigned char *t, size_t st, size_t w, size_t cap)
{{
    size_t i, j, k, m, kl;
    w = {p}_run_end(t, st, w, cap);
    if (w == {none})
        return w;
    for (i = j = st; i < w;) {{
        for (k = 0; k < {len(items)}; k++) {{
            kl = {p}_fbkoff[k + 1] - {p}_fbkoff[k];
            for (m = 0; m < kl && i + m < w && t[i + m] == {p}_fbkey[{p}_fbkoff[k] + m]; m++)
                ;
            if (m == kl)
                break;
        }}
        if (k == {len(items)}) {{
            t[j++] = t[i++];
            continue;
        }}
{put}        i += kl;
    }}
    return j;
}}
"""


_HEX_BYTE = re.compile(r"\+?[0-9A-Fa-f]+")


def _fallback_byte(token: str) -> int | None:
    """The byte of a <0xHH> token as ByteFallback reads it (Rust's
    ``u8::from_str_radix`` of the two bytes after "<0x")."""
    raw = token.encode("utf-8")
    if len(raw) != 6 or not raw.startswith(b"<0x") or not raw.endswith(b">"):
        return None
    hexa = raw[3:5].decode("utf-8", "replace")
    return int(hexa, 16) if _HEX_BYTE.fullmatch(hexa) else None


_D_SPECIAL, _D_BYTE, _D_NONE, _D_SPACE, _D_CONT, _D_META = 1, 2, 4, 8, 16, 32


def _wp_cleanup(text: str) -> str:
    """tokenizers' cleanup of the WordPiece decoder (per token)."""
    for src, dst in ((" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"),
                     (" n't", "n't"), (" 'm", "'m"), (" do not", " don't"), (" 's", "'s"),
                     (" 've", "'ve"), (" 're", "'re")):
        text = text.replace(src, dst)
    return text


def _wp_piece(token: str, prefix: str, clean: bool) -> tuple[str, int]:
    """The piece and flags of *token* with the WordPiece decoder: first in
    the text clean(token); after it clean(token without the prefix)
    (_D_CONT: the piece, the prefix in front when first), else
    clean(" " + token) (_D_SPACE: " " in front of the piece)."""
    def c(t):
        return _wp_cleanup(t) if clean else t

    first = c(token)
    if token.startswith(prefix):
        rest = c(token[len(prefix):])
        if first == prefix + rest:
            return rest, _D_CONT
    else:
        rest = c(" " + token)
        if rest == " " + first:
            return first, _D_SPACE
        if rest == first:
            return first, 0
    raise UnsupportedError("decoder WordPiece cleanup across a token's spaces")

_RT_LOSSY = r"""
/* Write U+FFFD at t[w]: the new w, or P_NONE when cap is too small. */
static size_t P_fffd(unsigned char *t, size_t w, size_t cap)
{
    if (cap - w < 3)
        return P_NONE;
    t[w] = 0xEF;
    t[w + 1] = 0xBF;
    t[w + 2] = 0xBD;
    return w + 3;
}

/* The UTF-8 sequence being written: it starts at t[st] and needs 'need'
 * more continuation bytes, the next one in [lo, hi]. */
struct P_seq {
    size_t st, need;
    unsigned char lo, hi;
};

/* Append byte c to t[0, w) like String::from_utf8_lossy over the whole
 * output: a sequence cut short or a byte that starts none becomes U+FFFD
 * (one per maximal subpart).  The new w, or P_NONE when cap is too small.
 * Byte after byte by nature (a state machine), so this step is serial. */
static size_t P_lossy(struct P_seq *q, unsigned char *t, size_t w, size_t cap,
                      unsigned char c)
{
    if (q->need != 0 && c >= q->lo && c <= q->hi) {
        q->need--;
        q->lo = 0x80;
        q->hi = 0xBF;
    } else {
        if (q->need != 0) {
            q->need = 0;
            w = P_fffd(t, q->st, cap);
            if (w == P_NONE)
                return w;
        }
        q->st = w;
        if (c >= 0xC2 && c <= 0xF4) {
            q->need = c >= 0xF0 ? 3u : c >= 0xE0 ? 2u : 1u;
            q->lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
            q->hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
        } else if (c >= 0x80) {
            return P_fffd(t, w, cap);
        }
    }
    if (w == cap)
        return P_NONE;
    t[w] = c;
    return w + 1;
}
"""

_RT_RUN = r"""
/* The end of a run of <0xHH> tokens, written to t[st, w): the bytes if
 * they are valid UTF-8, else U+FFFD per byte (ByteFallback).  P_NONE when
 * cap is too small. */
static size_t P_run_end(unsigned char *t, size_t st, size_t w, size_t cap)
{
    size_t i, l, k = w - st;
    /* Sequence after sequence (each starts where the last ended): serial. */
    for (i = st; i < w; i += l)
        if (P_cp(t, w, i, &l) == 0xFFFFFFFFu)
            break;
    if (i == w)
        return w;
    if (k > (cap - st) / 3)
        return P_NONE;
    for (i = 0; i < k; i++) {
        t[st + 3 * i] = 0xEF;
        t[st + 3 * i + 1] = 0xBF;
        t[st + 3 * i + 2] = 0xBD;
    }
    return st + 3 * k;
}
"""


def _decode(prefix: str, tok: dict, dec: _Decoder, normalized: dict) -> str:
    """``<prefix>_decode``: ids to text like ``Tokenizer.decode``.  Every id
    maps to its piece, the token after the per-token decoders: an added
    token's content (*normalized*: of a normalized one, by id), else the
    model's token; ids without either are dropped, special added tokens on
    request."""
    p, none = prefix, f"{prefix.upper()}_NONE"
    tokens = {i: t for t, i in tok["model"]["vocab"].items()}
    added = {t["id"]: t for t in tok.get("added_tokens", [])}
    special = {t["content"] for t in added.values() if t.get("special")}
    tokens.update((i, normalized.get(i, t["content"])) for i, t in added.items())
    b2u = {c: b for b, c in bytes_to_unicode().items()}
    n = max(tokens, default=0) + 1  # at least 1: `id >= 0` is a warning
    blob, off, flags, most = bytearray(), [0], [], 1
    for i in range(n):
        token = original = tokens.get(i)
        flag = 0
        if token is None:
            piece, flag = b"", _D_NONE
        elif dec.wordpiece:
            text, flag = _wp_piece(token, *dec.wordpiece)
            piece = text.encode("utf-8")
            most = max(most, len(dec.wordpiece[0].encode()) + len(piece) + 1)
        elif dec.byte_level:
            piece = (bytes(b2u[c] for c in token) if all(c in b2u for c in token)
                     else token.encode("utf-8"))
            most = max(most, 3 * len(piece))  # U+FFFD per byte at worst
        else:
            if dec.meta and dec.meta in token:
                flag = _D_META  # replaced when copied: first or not
            for src, dst in [] if flag & _D_META else dec.replace:
                token = token.replace(src, dst)
            b = _fallback_byte(token) if dec.byte_fallback else None
            if b is None:
                token = "".join(dec.fb_map.get(c, c) for c in token)
            piece = token.encode("utf-8") if b is None else bytes([b])
            flag |= 0 if b is None else _D_BYTE
            most = max(most, 3 if b is not None else len(piece) + len(dec.sep))
        if original in special:  # tokenizers drops it before the decoders
            flag |= _D_SPECIAL
        blob += piece
        off.append(len(blob))
        flags.append(flag)
    flag_doc = (f"{_D_SPECIAL}: special, {_D_BYTE}: a <0xHH> token (the piece is its"
                f" byte), {_D_NONE}: no token")
    if dec.meta:
        flag_doc += f", {_D_META}: the piece has the replacement (as it is)"
    if dec.wordpiece:
        flag_doc += (f", {_D_SPACE}: \" \" before the piece unless first, {_D_CONT}: the"
                     f" prefix before the piece when first")
    out = [
        f"/* The piece of id i: {p}_dblob[{p}_doff[i], {p}_doff[i + 1]). */",
        _c_bytes(f"{p}_dblob", bytes(blob)),
        _c_array("uint32_t", f"{p}_doff", off),
        f"/* {flag_doc}. */",
        _c_array("uint8_t", f"{p}_dflag", flags, per_line=20),
    ]
    run_end = f"{p}_run_end"
    if dec.fb_map:
        out.append(_run_map_c(p, dec.fb_map))
        run_end = f"{p}_run_map"
    decl = ["    unsigned char *t = (unsigned char *)text;",
            "    size_t i, k, w = 0;"]
    if dec.byte_level:
        decl.append("    struct P_seq q = {0, 0, 0x80, 0xBF};".replace("P_", f"{p}_"))
    if dec.byte_fallback:
        decl.append(f"    size_t run = {none}; /* start of a run of <0xHH> tokens */")
    if dec.sep or dec.wordpiece or dec.meta:
        decl.append("    bool first = true;")
    body = [
        "    for (i = 0; i < n; i++) {",
        "        uint32_t id = ids[i];",
        "        uint8_t f;",
        f"        if (id >= {n})",
        "            continue;",
        f"        f = {p}_dflag[id];",
        f"        if (f & {_D_NONE} || (skip_special && f & {_D_SPECIAL}))",
        "            continue;",
    ]
    if dec.byte_fallback:
        body += [
            f"        if (f & {_D_BYTE}) {{",
            f"            if (run == {none})",
            "                run = w;",
            "            if (w == cap)",
            f"                return {none};",
            f"            t[w++] = {p}_dblob[{p}_doff[id]];",
            "            continue;",
            "        }",
            f"        if (run != {none}) {{",
            f"            w = {run_end}(t, run, w, cap);",
            f"            if (w == {none})",
            "                return w;",
            f"            run = {none};",
            "        }",
        ]
    if dec.sep:
        body += [
            "        if (!first) {",
            "            if (w == cap)",
            f"                return {none};",
            f"            t[w++] = {dec.sep.encode()[0]};",
            "        }",
            "        first = false;",
        ]
    if dec.wordpiece:
        wp = dec.wordpiece[0].encode("utf-8")
        body += [
            f"        if (f & {_D_SPACE} && !first) {{",
            "            if (w == cap)",
            f"                return {none};",
            "            t[w++] = ' ';",
            "        }",
        ]
        if wp:  # (an empty prefix: no check, `0 > cap - w` is a warning)
            body += [
                f"        if (f & {_D_CONT} && first) {{",
                f"            if ({len(wp)} > cap - w)",
                f"                return {none};",
            ] + [f"            t[w++] = {b};" for b in wp] + ["        }"]
        body.append("        first = false;")
    if dec.meta:
        mr = dec.meta.encode("utf-8")
        hit = " && ".join(f"{p}_dblob[k + {j}] == {b}" for j, b in enumerate(mr))
        body += [
            f"        if (f & {_D_META}) {{ /* Metaspace: the replacement is \" \", the first"
            " token drops it */",
            f"            for (k = {p}_doff[id]; k < {p}_doff[id + 1];) {{",
            f"                bool r = {p}_doff[id + 1] - k >= {len(mr)} && {hit};",
            "                if (r && first) {",
            f"                    k += {len(mr)};",
            "                    continue;",
            "                }",
            "                if (w == cap)",
            f"                    return {none};",
            f"                t[w++] = r ? ' ' : {p}_dblob[k];",
            f"                k += r ? {len(mr)} : 1;",
            "            }",
            "            first = false;",
            "            continue;",
            "        }",
            "        first = false;",
        ]
    if dec.byte_level:
        body += [
            f"        for (k = {p}_doff[id]; k < {p}_doff[id + 1]; k++) {{",
            f"            w = {p}_lossy(&q, t, w, cap, {p}_dblob[k]);",
            f"            if (w == {none})",
            "                return w;",
            "        }",
            "    }",
            "    if (q.need != 0) /* the text ends in a sequence cut short */",
            f"        w = {p}_fffd(t, q.st, cap);",
        ]
    else:
        body += [
            f"        if ({p}_doff[id + 1] - {p}_doff[id] > cap - w)",
            f"            return {none};",
            f"        for (k = {p}_doff[id]; k < {p}_doff[id + 1]; k++)",
            f"            t[w++] = {p}_dblob[k];",
            "    }",
        ]
        if dec.byte_fallback:
            body += [f"    if (run != {none})",
                     f"        w = {run_end}(t, run, w, cap);"]
    if dec.strip:
        content, count = dec.strip
        raw = content.encode("utf-8")
        match = " && ".join(f"t[s + {j}] == {b}" for j, b in enumerate(raw))
        decl.append("    size_t s = 0;")
        body += [
            f"    if (w == {none})",
            "        return w;",
            f"    /* Strip: up to {count} leading U+{ord(content):04X} */",
            f"    for (i = 0; i < {count} && w - s >= {len(raw)} && {match}; i++)",
            f"        s += {len(raw)};",
            "    for (i = s; i < w; i++)",
            "        t[i - s] = t[i];",
            "    w -= s;",
        ]
    body.append("    return w;")
    # With the clean-up, the decode of tokenizers is a static function: the
    # streaming decoder (DecodeStream, without the clean-up) uses it.
    raw = f"{p}_decode_raw" if dec.cleanup else f"{p}_decode"
    link = "static " if dec.cleanup else ""
    out.append(f"""
/* Decode ids[0, n) to UTF-8 text like tokenizers' decode, without the
 * special added tokens if skip_special.  Returns the length of the text,
 * or (size_t)-1 when cap is too small; cap >= {most} * n always suffices.
 * Writing the text is serial (each id's piece starts where the last ended). */
{link}size_t {raw}(const uint32_t *ids, size_t n, bool skip_special, char *text, size_t cap)
{{
{chr(10).join(decl)}
{chr(10).join(body)}
}}
""")
    if dec.cleanup:
        out.append(_cleanup_c(p))
        out.append(f"""
/* Decode ids[0, n) to UTF-8 text like transformers' decode: tokenizers'
 * decode, then the clean-up of the model's tokenizer_config.json
 * (clean_up_tokenization_spaces).  Without the special added tokens if
 * skip_special.  Returns the length of the text, or (size_t)-1 when cap is
 * too small; cap >= {most} * n always suffices. */
size_t {p}_decode(const uint32_t *ids, size_t n, bool skip_special, char *text, size_t cap)
{{
    size_t w = {raw}(ids, n, skip_special, text, cap);
    if (w == {none})
        return w;
    return {p}_clean((unsigned char *)text, w);
}}
""")
    # The placeholders before the prefix, which may contain them.
    stream = _STREAM.replace("P_decode(", "P_decode_raw(") if dec.cleanup else _STREAM
    out.append(stream.replace("NTOK", str(n)).replace("MOST", str(2 * most))
               .replace("F_NONE", str(_D_NONE)).replace("F_SPECIAL", str(_D_SPECIAL))
               .replace("P_NONE", none).replace("P_", f"{p}_"))
    return "\n".join(out)


# tokenizers' DecodeStream::step: the window ids[0, n) is decoded, and so is
# its context ids[0, pi) (the ids of the last text); the text beyond the
# context's is new once it is longer and does not end in U+FFFD.  Then the
# window keeps only the ids since the context.  Ids decode drops (without a
# token, special when skipped) do not enter the window as they change
# neither text; the step still checks the window (after an InvalidPrefix it
# fails again, as in tokenizers).
_STREAM = r"""
/* Streaming decoding (tokenizers' DecodeStream), one id at a time as a
 * model emits them.  The caller owns the state and its id buffer, e.g.
 *     uint32_t buf[64];
 *     struct P_stream st = {buf, 64, 0, 0, true};   (skip_special: true)
 * The window holds the ids since the last text but one; it grows while
 * the text so far ends in U+FFFD or is empty. */
struct P_stream {
    uint32_t *ids;
    size_t cap, n, pi; /* the window ids[0, n), its context ids[0, pi) */
    bool skip_special;
};

/* Add id to the stream st.  Returns the length of the new text written to
 * text, 0 if there is none yet; (size_t)-1 when st->cap or cap is too small
 * (the id is not added: retry with more room); (size_t)-2 when the text
 * would change what was returned before (DecodeStream's InvalidPrefix; the
 * id stays added).  cap >= MOST * (st->n + 1) always suffices. */
size_t P_decode_step(struct P_stream *st, uint32_t id, char *text, size_t cap)
{
    unsigned char *t = (unsigned char *)text;
    size_t a, b, i;
    bool keep = id < NTOK && !(P_dflag[id] & F_NONE)
                && !(st->skip_special && P_dflag[id] & F_SPECIAL);
    if (keep && st->n == st->cap)
        return P_NONE;
    if (keep)
        st->ids[st->n++] = id;
    a = P_decode(st->ids, st->pi, st->skip_special, text, cap);
    b = a == P_NONE ? a : P_decode(st->ids, st->n, st->skip_special, text + a, cap - a);
    if (b == P_NONE) {
        st->n -= keep;
        return P_NONE;
    }
    if (b <= a /* no new text, or it ends in U+FFFD: wait */
        || (b >= 3 && t[a + b - 3] == 0xEF && t[a + b - 2] == 0xBF && t[a + b - 1] == 0xBD))
        return 0;
    for (i = 0; i < a; i++)
        if (t[i] != t[a + i])
            return P_NONE - 1;
    for (i = 0; i < b - a; i++)
        t[i] = t[2 * a + i];
    for (i = st->pi; i < st->n; i++)
        st->ids[i - st->pi] = st->ids[i];
    st->n -= st->pi;
    st->pi = st->n;
    return b - a;
}
"""


_CHAT_MAIN = r"""    if (argc > 1 && argv[1][0] == 'c') {
        static struct P_chat_msg msgs[1 << 12];
        static char tools[1 << 20];
        struct P_chat st;
        struct P_date date;
        unsigned long agp, nmsg, rl, k, more, j, nl, js;
        long cl, tl, jl, vl;
        P_chat_init(&st, msgs, sizeof msgs / sizeof msgs[0], dec, sizeof dec);
        if (scanf("%lu %d %d %d %lu %ld", &agp, &date.year, &date.month, &date.day, &nmsg,
                  &jl) != 6 || getchar() != '\n' || jl > (long)sizeof tools
            || (jl > 0 && fread(tools, 1, (size_t)jl, stdin) != (size_t)jl))
            return 1;
        for (k = 0; k < nmsg; k++) {
            unsigned long c, t, v;
            if (scanf("%lu %ld %ld %lu", &rl, &cl, &tl, &more) != 4 || getchar() != '\n'
                || rl > sizeof text)
                return 1;
            c = cl > 0 ? (unsigned long)cl : 0;
            t = tl > 0 ? (unsigned long)tl : 0;
            if (c > sizeof text - rl || t > sizeof text - rl - c
                || fread(text, 1, rl + c + t, stdin) != rl + c + t)
                return 1;
            if (!P_chat_add(&st, text, rl, cl < 0 ? NULL : text + rl, c,
                            tl < 0 ? NULL : text + rl + c, t))
                return 1;
            for (j = 0; j < more; j++) {
                if (scanf("%lu %ld %lu", &nl, &vl, &js) != 3 || getchar() != '\n'
                    || nl >= sizeof text)
                    return 1;
                v = vl > 0 ? (unsigned long)vl : 0;
                if (v > sizeof text - nl - 1 || fread(text, 1, nl, stdin) != nl
                    || fread(text + nl + 1, 1, v, stdin) != v)
                    return 1;
                text[nl] = '\0';
                if (!(js ? P_chat_set_json : P_chat_set)(&st, text,
                                                         vl < 0 ? NULL : text + nl + 1, v))
                    return 1;
            }
        }
        m = P_chat_render(&st, agp != 0, date.year ? &date : NULL, jl < 0 ? NULL : tools,
                          jl > 0 ? (size_t)jl : 0, text, sizeof text);
        if (m >= (size_t)-2) {
            printf("%d\n", m == (size_t)-1 ? -1 : -2);
            return 0;
        }
        printf("%lu\n", (unsigned long)m);
        fwrite(text, 1, m, stdout);
        return 0;
    }
"""

_CHAT_DOC = """With "chat": read "<add_generation_prompt> <year> <month> <day>
 * <messages> <tools length>" (the date of strftime_now; year 0: none; the
 * tools' JSON text, -1: none), a newline, the tools, then per
 * message "<role length> <content length> <reasoning_content length>
 * <more>" (-1: the field left out), a newline, the role, the content and
 * the reasoning_content, then per more field "<name length> <value length>
 * <json>" (json 1: chat_set_json's, else chat_set's), a newline, the name
 * and the value; render the chat
 * template, print the prompt's length and the prompt (-1: too long, -2:
 * the template's error)."""


_MAIN = r"""
#include <stdio.h>

/* Test driver: encode stdin, print the ids; then decode them without and
 * with the special tokens, print each text's length and the text; then the
 * same per id with the streaming decoder (length 0: no text yet, -2:
 * InvalidPrefix).  With the argument "special": the special token
 * constants, "<role> <id>" per role, then "id <id>" per special added
 * token.  CHAT_DOC */
int main(int argc, char **argv)
{
    static char text[1 << 20], dec[1 << 23];
    static uint32_t ids[1 << 20], win[1 << 20];
    size_t len, n, i, m;
    int skip;
    if (argc > 1 && argv[1][0] == 's') {
    SPECIAL
        return 0;
    }
CHAT    len = fread(text, 1, sizeof text, stdin);
    n = P_encode(text, len, ids, sizeof ids / sizeof ids[0]);
    if (n == (size_t)-1)
        return 1;
    for (i = 0; i < n; i++)
        printf(i ? " %lu" : "%lu", (unsigned long)ids[i]);
    printf("\n");
    for (skip = 1; skip >= 0; skip--) {
        m = P_decode(ids, n, skip, dec, sizeof dec);
        if (m == (size_t)-1)
            return 1;
        printf("%lu\n", (unsigned long)m);
        fwrite(dec, 1, m, stdout);
    }
    for (skip = 1; skip >= 0; skip--) {
        struct P_stream st;
        st.ids = win;
        st.cap = sizeof win / sizeof win[0];
        st.n = st.pi = 0;
        st.skip_special = skip;
        for (i = 0; i < n; i++) {
            m = P_decode_step(&st, ids[i], dec, sizeof dec);
            if (m == (size_t)-1)
                return 1;
            if (m == (size_t)-2) {
                printf("-2\n");
                continue;
            }
            printf("%lu\n", (unsigned long)m);
            fwrite(dec, 1, m, stdout);
        }
    }
    return 0;
}
"""


def _normalized(token: dict) -> bool:
    """Whether an added token is matched in the normalized text: by default
    the non-special ones (``tokenizers``' AddedToken)."""
    return token.get("normalized", not token.get("special", False))


@functools.lru_cache(maxsize=8)
def _regex_code(regex: str, prefix: str, encoding: str, syntax: str) -> tuple[str, str]:
    """The C code of *regex*'s scan, its globals and match function
    (emx_regex_cgen: most of generate's time), once per process: the same
    tokenizer generated again (tests, reports) reuses it; a few entries (a
    DFA's tables may be large).  A PatternError is not cached (raised
    again).  A test patching ``emx_regex_cgen.generate`` clears it first
    (``_regex_code.cache_clear()``)."""
    # linkage static: rule 7, only the API is external.
    code = emx_regex_cgen.generate(regex, scan=True, prefix=prefix, linkage="static",
                                   encoding=encoding, syntax=syntax)
    return code.globals, code.match_function


def generate(tokenizer: dict | str, prefix: str = "tok", emit_main: bool = False,
             config: dict | str | None = None, clean_up_bpe: bool = False,
             chat_template: str | None = None) -> str:
    """C source encoding text like *tokenizer* (a parsed ``tokenizer.json``
    or its text).  *config*, the model's ``tokenizer_config.json`` (parsed
    or its text), names the special tokens' roles (BOS, EOS, ...) and asks
    for the clean-up of ``decode`` (``clean_up_tokenization_spaces``), done
    as transformers 5 does: not for BPE unless *clean_up_bpe* (as
    transformers 4).  *chat_template*, the model's chat template (Jinja,
    see :func:`emx_tokenizer_cgen.chat.select_template`), adds
    ``<prefix>_chat_render`` (with the special tokens of *config*).  Raises
    :class:`UnsupportedError` for features not supported yet."""
    tok = json.loads(tokenizer) if isinstance(tokenizer, str) else tokenizer
    tok = _unigram_vocab(tok)
    if isinstance(config, str):
        config = json.loads(config)
    chat = None
    if chat_template is not None:
        try:
            chat = _chat.translate(prefix, chat_template, config)
        except _chat.TemplateUnsupported as e:
            raise UnsupportedError(f"chat template: {e}") from e
    norm = _check_unsupported(tok)
    dec = _decoder(tok.get("decoder"))
    dec.cleanup = cleanup(tok, config, clean_up_bpe)
    nfc = norm.nfc
    byte_level = _byte_level(tok)
    pre_node = tok.get("pre_tokenizer")
    wordpiece = _wordpiece_model(tok)
    unigram = tok["model"].get("type") == "Unigram"
    meta_split = None
    if unigram and not byte_level:
        pre_node, meta_split = _metaspace_split(pre_node)
    word_norm = None if byte_level else _metaspace(pre_node, norm)
    if word_norm is None:
        word_norm = norm
    elif wordpiece:
        raise UnsupportedError("WordPiece with a Metaspace pre-tokenizer")
    else:
        pre_node = None  # Metaspace runs in the word function
    levels = (_pre_tokenizer_levels(pre_node) if byte_level
              else _char_levels(pre_node, norm))
    model = tok["model"]
    vocab = model["vocab"]
    added = [t for t in tok.get("added_tokens", []) if t["content"]]
    if any(vocab.get(t["content"], t["id"]) != t["id"] for t in added):
        # tokenizers gives such a token the model's id and renumbers the
        # added tokens after it.
        raise UnsupportedError("added token with another id than in the vocabulary")
    # a normalizer stage in the pipeline
    if norm.regex and any(_normalized(t) for t in added):
        # (their normalized content would need the regex run here)
        raise UnsupportedError("normalized added tokens with normalizer Replace of a regex")
    # Replace / Prepend: a stage of the pipeline for Unigram, and for BPE
    # over characters with normalized added tokens (they match the
    # normalized text, so it is normalized before they split it); else in
    # the word function.
    replace = bool(norm.charmap or norm.prefix or norm.regex) and (
        unigram or any(_normalized(t) for t in added))
    if replace and not unigram:
        word_norm = _Norm()  # (the stage did it)
    staged = (nfc or norm.bert is not None or norm.precompiled is not None or replace
              or "strip" in norm.steps)
    if staged:  # tokenizers matches normalized tokens by their normalized content
        added = [{**t, "content": norm.apply(t["content"])} if _normalized(t) else t
                 for t in added]
        if not all(t["content"] for t in added):
            # (tokenizers then splits the text at every position)
            raise UnsupportedError("normalized added token normalized to nothing")
    if any(t.get("single_word") for t in added):
        raise UnsupportedError("added token single_word")
    groups = [
        ("added_raw", [t for t in added if not _normalized(t)]),
        ("added_norm", [t for t in added if _normalized(t)]),
    ]
    groups = [(name, toks) for name, toks in groups if toks]

    p = prefix
    constants, prints = _special_constants(p, tok, config)
    includes = ["stddef.h", "stdint.h", "stdbool.h"] + (["float.h"] if unigram else [])
    out = [
        "/* Generated by emx-tokenizer-cgen - do not edit. */",
        "",
        *(f"#include <{i}>" for i in includes),
        "",
        *([constants] if constants else []),
        _runtime(p, any(not lv.byte_level for lv in levels) or bool(norm.regex), bool(groups),
                 staged or not (byte_level or wordpiece), dec),
    ]
    for i, level in enumerate(levels):
        encoding, syntax = ("bytes", "re2") if level.byte_level else ("utf8", "oniguruma")
        try:
            code = _regex_code(level.regex, f"{p}_re{i}", encoding, syntax)
        except emx_regex_cgen.PatternError as e:
            if not level.byte_level:
                raise
            raise UnsupportedError(f"Split after ByteLevel: {e}") from e
        # The DFA scan is serial by nature (one state after the other); the
        # requirements allow it as no data-parallel form exists.
        out += list(code)
    for name, toks in groups:
        out.append(_added_group(p, name, toks))
    before, after = _special_ids(tok.get("post_processor"))
    if wordpiece:
        out.append(_wordpiece(p, model, vocab))
    elif unigram:
        out.append(_unigram(p, model, vocab))
    else:
        out.append(_bpe(p, model, vocab) if byte_level
                   else _char_bpe(p, model, vocab, word_norm, len(before)))
    if nfc:
        out.append(_nfc.c_tables(p, compose=norm.compose, compat=norm.compat))
    if norm.bert:
        out += [_nfc.c_tables(p, compose=False) if norm.bert.strip else _nfc.c_utf8(p),
                _bert.c_tables(p, norm.bert)]
    if norm.precompiled:
        out.append(_precompiled.c_tables(p, norm.precompiled))

    def norm_stage(nxt: str) -> str:
        """The normalizer stages before *nxt*, in its order: the first's
        name.  (Replace / Prepend in the word function: no stage.)"""
        for step in reversed(norm.steps):
            if step == "bert":
                assert norm.bert
                out.append(_bert.c_stage(p, "bert", nxt, norm.bert))
                nxt = f"{p}_bert"
            elif step == "precompiled":
                out.append(_precompiled.c_stage(p, "precompiled", nxt))
                nxt = f"{p}_precompiled"
            elif step == "strip":
                out.append(_strip_c(p, nxt))
                nxt = f"{p}_strip"
            elif step == "nfc":
                form = "nfc" if norm.compose else "nfd"
                out.append(_nfc.c_stage(p, form, nxt, compat=norm.compat,
                                        compose=norm.compose))
                nxt = f"{p}_{form}"
            elif not replace:
                continue
            elif step == "map":
                out.append(_replace_c(p, norm, nxt))
                nxt = f"{p}_replace"
            else:
                assert isinstance(step, tuple)
                i = step[1]
                rx, content = norm.regex[i]
                out.extend(_regex_code(rx, f"{p}_nrx{i}", "utf8", "oniguruma"))
                out.append(_replace_regex_c(p, i, content, nxt))
                nxt = f"{p}_nrx{i}_replace"
        return nxt

    # The pipeline, last stage first: the non-normalized added tokens split
    # the text, the rest is normalized, then the normalized added tokens,
    # the splits and BPE (tokenizers' AddedVocabulary::extract_and_normalize).
    stages = [f"{p}_word"]
    if meta_split:
        out.append(_metaspace_c(p, stages[-1], *meta_split))
        stages.append(f"{p}_meta")
    for i in reversed(range(len(levels))):
        name = f"split{i}"
        out.append(_regex_split(p, name, f"{p}_re{i}_find", levels[i], stages[-1]))
        stages.append(f"{p}_{name}")
    for name, _ in reversed(groups):
        if name == "added_raw" and staged:
            stages.append(norm_stage(stages[-1]))
        stage = f"{name}_split"
        out.append(_added_split(p, stage, name, stages[-1]))
        stages.append(f"{p}_{stage}")
    if staged and stages[-1] != f"{p}_added_raw_split":
        stages.append(norm_stage(stages[-1]))
    nspecial = len(before) + len(after)
    per_byte = (1 if byte_level or wordpiece
                else 3 if unigram else _char_bound(model, vocab, word_norm))
    if meta_split:
        # A part of n bytes (its delimiter or the start of a segment) is
        # n + r bytes at most (r: the replacement's), at the end of the ids
        # buffer, and its lattice 3 ids per byte: per byte worst for n = 1.
        r = len(meta_split[0].encode("utf-8"))
        per_byte = 3 * (1 + r) + -(-(1 + r) // 4)
    # The normalizer stages, the last first: a stage holds its code points
    # (cps per byte of its text) and its text (text bytes per byte) in
    # ids[out, cap), the text at the end; the stages after it have the ids
    # buffer before the text (per_byte per byte of the text), rounded down.
    for step in reversed(norm.steps):
        cps = Fraction(0)
        if step == "bert":
            assert norm.bert
            cps, text = _bert.growth(norm.bert)
        elif step == "precompiled":
            assert norm.precompiled
            text = norm.precompiled.growth()
        elif step == "nfc":
            if per_byte == 1 and norm.compose:  # (the tighter bound of NFC alone)
                per_byte = _nfc.per_byte(norm.compat)
                continue
            cps, text = _nfc.growth(norm.compat)
        elif step == "strip":  # (never longer)
            text = Fraction(1)
        elif not replace:
            continue
        elif step == "map":
            text = _replace_growth(norm)
        else:
            assert isinstance(step, tuple)
            text = _replace_regex_growth(*norm.regex[step[1]])
        per_byte = math.ceil(max(cps + text / 4, text * (per_byte + Fraction(1, 4)))
                             + Fraction(3, 4))
    bound = (f"{per_byte} * len" if per_byte > 1 else "len") + (
        f" + {nspecial}" if nspecial else "")
    limit, last, padding = _cut_pad(tok, nspecial)
    whole = ("\n * (also with truncation: the text is encoded whole)" if limit is not None
             else "")
    if padding:
        fixed, multiple, front, pad_id = padding
        bound = (f"max({bound}, {fixed})" if fixed else bound) + (
            f" + {multiple - 1}" if multiple > 1 else "")
    if nspecial or limit is not None or padding:
        none = f"{p.upper()}_NONE"
        lines = [f"    size_t i, n = {len(before)};"]
        if nspecial:
            # The post-processor's special tokens around those of the text.
            out.append(_c_array("uint32_t", f"{p}_special", before + after))
            lines += [f"    if (cap < {nspecial})", f"        return {none};"]
        if before:
            lines += [f"    for (i = 0; i < {len(before)}; i++)",
                      f"        ids[i] = {p}_special[i];"]
        lines += [
            "    if (len != 0)",
            f"        n = {stages[-1]}((const unsigned char *)text, len, ids,"
            f" cap - {len(after)}, n);" if after else
            f"        n = {stages[-1]}((const unsigned char *)text, len, ids, cap, n);",
            f"    if (n == {none})",
            "        return n;",
        ]
        if limit is not None:
            # The text's first (or last) limit ids.
            keep, cut = len(before) + limit, f"        n = {len(before) + limit};"
            if last and limit:
                lines += [f"    if (n > {keep}) {{", f"        for (i = 0; i < {limit}; i++)",
                          f"            ids[{len(before)} + i] = ids[n - {limit} + i];",
                          cut, "    }"]
            else:
                lines += [f"    if (n > {keep})", cut]
        if after:
            lines += [f"    for (i = 0; i < {len(after)}; i++)",
                      f"        ids[n + i] = {p}_special[{len(before)} + i];"]
            lines += [f"    n += {len(after)};"] if padding else []
        if padding:
            # To the fixed length or to a multiple; in front or behind.
            lines += ["    {", "        size_t m = n;"]
            if fixed:
                lines += [f"        if (m < {fixed})", f"            m = {fixed};"]
            if multiple > 1:
                lines += [f"        m += ({multiple} - m % {multiple}) % {multiple};"]
            lines += ["        if (m > cap)", f"            return {none};"]
            if front:
                lines += ["        for (i = m; i-- > m - n;)",
                          "            ids[i] = ids[i - (m - n)];",
                          "        for (i = 0; i < m - n; i++)",
                          f"            ids[i] = {pad_id}u;"]
            else:
                lines += ["        for (i = n; i < m; i++)", f"            ids[i] = {pad_id}u;"]
            lines += ["        n = m;", "    }"]
        lines.append(f"    return n + {len(after)};" if after and not padding
                     else "    return n;")
        if not (before or after or padding or (last and limit)):
            lines.insert(1, "    (void)i;")
        body = "\n".join(lines)
    else:
        body = f"""    if (len == 0)
        return 0;
    return {stages[-1]}((const unsigned char *)text, len, ids, cap, 0);"""
    out.append(f"""
/* Encode text[0, len) to token ids.  Returns their number, or (size_t)-1
 * when cap is too small; cap >= {bound} always suffices{whole}. */
size_t {p}_encode(const char *text, size_t len, uint32_t *ids, size_t cap)
{{
{body}
}}
""")
    # tokenizers keeps a normalized added token by its normalized content
    # (also its token: decoded so).
    out.append(_decode(p, tok, dec, {t["id"]: t["content"] for t in added if _normalized(t)}))
    if chat is not None:
        out.append(chat)
    if emit_main:
        main = _MAIN.replace("CHAT_DOC", _CHAT_DOC if chat else "").replace(
            "CHAT", _CHAT_MAIN if chat else "")
        out.append(main.replace("P_", f"{p}_").replace("    SPECIAL\n", "".join(
            line + "\n" for line in prints)))
    return "\n".join(out)

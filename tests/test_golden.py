"""Golden tests: the committed tokenizer.json and C code of every case in
``golden_cases.py`` match what the generator writes now, and the C code,
compiled with the flags of the C code requirements, encodes the golden
texts to the ids ``tokenizers`` recorded and decodes them to its texts, at
once and streaming.  After an intended
change of the generated code: ``python tools/update_golden.py``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from golden_cases import CASES, CHATS, CONFIGS, DATE, TEXTS

from emx_tokenizer_cgen import generate
from emx_tokenizer_cgen.chat import select_template

GOLDEN = Path(__file__).parent / "golden"
CFLAGS = ["-std=c99", "-Wall", "-Wextra", "-Wshadow", "-pedantic", "-Werror"]
_HINT = "regenerate with: python tools/update_golden.py"


@pytest.mark.parametrize("name", CASES)
def test_golden(name):
    _, tokenizer = CASES[name]
    stored = json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))
    assert stored == tokenizer, f"{name}.json is stale; {_HINT}"
    code = (GOLDEN / f"{name}.c").read_text(encoding="utf-8")
    template = select_template(CONFIGS.get(name), None)
    assert code == generate(tokenizer, config=CONFIGS.get(name), chat_template=template), \
        f"{name}.c differs from generate(); {_HINT}"


_DRIVER = r"""
#include <stdio.h>

/* The ids, then the decoded texts without and with special tokens, each
 * after its length; then the same streaming, per id (length 0: no text). */
int main(void)
{
    static char text[4096], dec[4096];
    static uint32_t ids[4096], win[4096];
    size_t len = fread(text, 1, sizeof text, stdin), n, i, m;
    int skip;
    n = tok_encode(text, len, ids, sizeof ids / sizeof ids[0]);
    if (n == (size_t)-1)
        return 1;
    for (i = 0; i < n; i++)
        printf(" %lu", (unsigned long)ids[i]);
    printf("\n");
    for (skip = 1; skip >= 0; skip--) {
        m = tok_decode(ids, n, skip, dec, sizeof dec);
        if (m == (size_t)-1)
            return 1;
        printf("%lu\n", (unsigned long)m);
        fwrite(dec, 1, m, stdout);
    }
    for (skip = 1; skip >= 0; skip--) {
        struct tok_stream st = {win, sizeof win / sizeof win[0], 0, 0, false};
        st.skip_special = skip;
        for (i = 0; i < n; i++) {
            m = tok_decode_step(&st, ids[i], dec, sizeof dec);
            if (m >= (size_t)-2)
                return 1;
            printf("%lu\n", (unsigned long)m);
            fwrite(dec, 1, m, stdout);
        }
    }
    return 0;
}
"""


@pytest.mark.skipif(shutil.which("clang") is None, reason="needs clang")
@pytest.mark.parametrize("name", CASES)
def test_golden_clang(name):
    """The C code compiles with clang (its warnings errors) too: a second
    compiler's warnings (e.g. -Wparentheses-equality, not gcc's)."""
    subprocess.run(["clang", *CFLAGS, "-fsyntax-only", str(GOLDEN / f"{name}.c")], check=True)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("name", CASES)
def test_golden_encodes(name, tmp_path):
    expected = json.loads((GOLDEN / f"{name}.oracle.json").read_text(encoding="utf-8"))
    assert list(expected) == TEXTS, f"{name}.oracle.json is stale; {_HINT}"
    c = tmp_path / "g.c"
    c.write_text((GOLDEN / f"{name}.c").read_text(encoding="utf-8") + _DRIVER,
                 encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(tmp_path / "g"), str(c)], check=True)
    for text, want in expected.items():
        out = subprocess.run([str(tmp_path / "g")], input=text.encode("utf-8"),
                             capture_output=True, check=True).stdout
        ids, rest = out.split(b"\n", 1)
        assert [int(v) for v in ids.split()] == want["ids"], (name, text)
        for key in ("decoded", "decoded_special"):
            got, rest = _chunk(rest)
            assert got == want[key], (name, text, key)
        for key in ("stream", "stream_special"):
            steps = []
            for _ in want["ids"]:
                got, rest = _chunk(rest)
                steps.append(got or None)  # "" is no text yet
            assert steps == want[key], (name, text, key)


def _chunk(out):
    """The text after its length line at the start of *out*, and the rest."""
    size, out = out.split(b"\n", 1)
    return out[:int(size)].decode("utf-8"), out[int(size):]


_CHAT_DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* argv[1]: add_generation_prompt, argv[2..4]: the date (year, month, day),
 * [argv[5]: the tools' JSON text];
 * per message on stdin "<role length>
 * <content length> <reasoning_content length> <more>\n<role><content>
 * <reasoning>" (-1: the field left out), then per more field "<name length>
 * <value length>\n<name><value>" (tok_chat_set's); prints the prompt's
 * length (-2: the template's error) and the prompt. */
int main(int argc, char **argv)
{
    static struct tok_chat_msg msgs[16];
    /* (text: the golden template's scratch grows with its cases; full:
     * the render's -1, exit 1) */
    static char text[32768], out[4096], buf[4096];
    struct tok_chat st;
    struct tok_date date;
    unsigned long rl, more, j, nl, v;
    long cl, tl;
    size_t m;
    tok_chat_init(&st, msgs, 16, text, sizeof text);
    while (argc > 1 && scanf("%lu %ld %ld %lu", &rl, &cl, &tl, &more) == 4
           && getchar() == '\n') {
        size_t c = cl > 0 ? (size_t)cl : 0, t = tl > 0 ? (size_t)tl : 0, n = rl + c + t;
        if (n > sizeof buf || fread(buf, 1, n, stdin) != n
            || !tok_chat_add(&st, buf, rl, cl < 0 ? NULL : buf + rl, c,
                             tl < 0 ? NULL : buf + rl + c, t))
            return 1;
        for (j = 0; j < more; j++) {
            if (scanf("%lu %lu", &nl, &v) != 2 || getchar() != '\n' || nl + 1 + v > sizeof buf
                || fread(buf, 1, nl, stdin) != nl || fread(buf + nl + 1, 1, v, stdin) != v)
                return 1;
            buf[nl] = '\0';
            if (!tok_chat_set(&st, buf, buf + nl + 1, v))
                return 1;
        }
    }
    if (argc < 5)
        return 1;
    date.year = atoi(argv[2]);
    date.month = atoi(argv[3]);
    date.day = atoi(argv[4]);
    m = tok_chat_render(&st, argv[1][0] == '1', &date, argc > 5 ? argv[5] : NULL,
                        argc > 5 ? strlen(argv[5]) : 0, out, sizeof out);
    if (m == (size_t)-1)
        return 1;
    printf("%ld\n", m == TOK_CHAT_ERROR ? -2L : (long)m);
    if (m != TOK_CHAT_ERROR)
        fwrite(out, 1, m, stdout);
    return 0;
}
"""

_CHAT_CASES = [name for name in CASES if select_template(CONFIGS.get(name), None)]


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("name", _CHAT_CASES)
def test_golden_chat(name, tmp_path):
    expected = json.loads((GOLDEN / f"{name}.chat.json").read_text(encoding="utf-8"))
    assert len(expected) == len(CHATS), f"{name}.chat.json is stale; {_HINT}"
    c = tmp_path / "g.c"
    c.write_text((GOLDEN / f"{name}.c").read_text(encoding="utf-8") + _CHAT_DRIVER,
                 encoding="utf-8")
    subprocess.run(["gcc", *CFLAGS, "-o", str(tmp_path / "g"), str(c)], check=True)
    for conv, want in zip(CHATS, expected):
        data = b""
        for msg in conv["messages"]:
            role, lens, body = msg["role"].encode(), [], b""
            for value in (msg.get("content"), msg.get("reasoning_content")):
                lens.append(-1 if value is None else len(value.encode()))
                body += b"" if value is None else value.encode()
            more = {k: v.encode() for k, v in msg.items()
                    if k not in ("role", "content", "reasoning_content") and isinstance(v, str)}
            data += f"{len(role)} {lens[0]} {lens[1]} {len(more)}\n".encode() + role + body
            for k, v in more.items():  # (chat_set's)
                data += f"{len(k.encode())} {len(v)}\n".encode() + k.encode() + v
        out = subprocess.run([str(tmp_path / "g"), str(int(conv["add_generation_prompt"])),
                              *map(str, DATE),
                              *([] if conv.get("tools") is None
                                else [json.dumps(conv["tools"], ensure_ascii=False)])],
                             input=data, capture_output=True, check=True).stdout
        size, rest = out.split(b"\n", 1)
        if isinstance(want, dict):
            assert int(size) == -2, (name, conv)
        else:
            assert rest[:int(size)].decode() == want, (name, conv)


@pytest.mark.parametrize("name", _CHAT_CASES)
def test_golden_chat_oracle_renders(name):
    # The golden conversations, at least half of them rendering (an error
    # everywhere pins the error path only).
    expected = json.loads((GOLDEN / f"{name}.chat.json").read_text(encoding="utf-8"))
    assert len(expected) == len(CHATS), f"{name}.chat.json is stale; {_HINT}"
    rendered = sum(not isinstance(want, dict) for want in expected)
    assert rendered * 2 >= len(expected), (name, rendered, len(expected))

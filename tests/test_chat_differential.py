"""Differential tests of the chat template translation: random templates
(of the constructs the translation knows) rendered by the generated C and by
Jinja under transformers' settings must agree, on several conversations;
a template Jinja fails on must fail the C render (-2).  A template the
translation refuses is skipped (the share translated is checked, so the
test does not pass by refusing all)."""

from __future__ import annotations

import datetime
import json
import random
import shutil

import jinja2
import pytest
from golden_cases import DATE
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from test_generator import chat  # noqa: F401  (the fixture)

from emx_tokenizer_cgen import UnsupportedError
from emx_tokenizer_cgen.chat import TemplateUnsupported, _Generation, translate

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

# Conversations: (role, content[, reasoning_content]); None: the field left out.
CONVERSATIONS = [
    [],
    [("user", "Hi")],
    [("system", "S"), ("user", "a"), ("assistant", "b")],
    [("user", None)],
    [("a", "x"), ("a", "y"), ("b", "")],
    [("\u3000 u\x85", " \u2028a b\xa0\t"), ("v", "\u200b")],
    [("a\"b\\", "\x01\n\r\t\b\f\x1f\x7f \u00e9"), ("x", None)],
    [("user", "q"), ("assistant", "a", "r\n"), ("assistant", None, "")],
    [("1_0", " -3.9e1 ", "\u0661"), ("7", "0.5", "x")],
]

SEEDS = range(160)
# What share of the random templates the translation must take (it takes
# far more; a regression to refusing them all fails).
MIN_TRANSLATED = 0.8


def _reference(template: str, messages, agp: bool, tools=None):
    """Jinja's prompt as transformers renders it (*tools* and documents:
    passed, none by default), -2 where Jinja fails."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=[_Generation, loopcontrols])

    def raise_exception(message):
        raise jinja2.TemplateError(message)

    # (jinja2's stubs type the globals narrower than a dict of anything)
    env.globals["raise_exception"] = raise_exception  # ty: ignore[invalid-assignment]

    def strftime_now(fmt: str) -> str:
        return datetime.date(*DATE).strftime(fmt)

    env.globals["strftime_now"] = strftime_now  # ty: ignore[invalid-assignment]

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                          sort_keys=sort_keys)

    env.filters["tojson"] = tojson  # transformers' (no HTML escapes)
    msgs = []
    for r, *rest in messages:  # [..., a dict: more fields (chat_set's)]
        more = rest.pop() if rest and isinstance(rest[-1], dict) else {}
        fields = dict(zip(("content", "reasoning_content"), rest)) | more
        msgs.append({"role": r} | {k: v for k, v in fields.items() if v is not None})
    try:
        return env.from_string(template).render(messages=msgs, add_generation_prompt=agp,
                                                tools=tools, documents=None)
    except (jinja2.TemplateError, TypeError, ZeroDivisionError):  # the render's error
        return -2
    except (ValueError, OverflowError) as e:  # range's (step 0, more than MAX_RANGE), a
        # slice's step 0, str.index's (rindex's) of a string not in it, a
        # for's unpacking of an item with another count of elements, a bad
        # format (a single brace, numbering mixed) of str.format, xmlattr's
        # key of whitespace, /, >, =, a bad % format (a string's: of odd,
        # even, divisibleby)
        if "range" not in str(e) and "values to unpack" not in str(e) \
                and str(e) != "incomplete format" \
                and not str(e).startswith("unsupported format character") \
                and not str(e).startswith("Invalid character in attribute name") \
                and str(e) not in ("slice step cannot be zero", "substring not found") \
                and not (".format(" in template
                         and ("format string" in str(e) or "format spec" in str(e)
                              or "field numbering" in str(e) or "end of string" in str(e))):
            raise
        return -2
    except IndexError as e:  # str.format's field of no positional argument
        if ".format(" not in template or not (str(e).startswith("Replacement index")
                                              or str(e) == "tuple index out of range"):
            raise
        return -2
    except KeyError as e:  # a slice of a dict (hashable since Python 3.12),
        # str.format's field of no keyword argument (its name in the template)
        slice_ = bool(e.args) and isinstance(e.args[0], slice)
        field = ".format(" in template and bool(e.args) and isinstance(e.args[0], str) \
            and "{" + e.args[0] in template
        if not slice_ and not field:
            raise
        return -2
    except AttributeError as e:  # dictsort's of a non-mapping (no items())
        if "dictsort" not in template or not str(e).endswith(" has no attribute 'items'"):
            raise
        return -2


class _Gen:
    """A random template: statements over typed expressions (str, bool,
    int), names and namespace attributes of known kinds."""

    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.vars: dict[str, str] = {}  # top-level variable: kind
        self.ns: dict[str, str] = {}  # attribute of the namespace ns: kind
        self.depth = 0
        self.loop = 0  # inside for bodies
        self.macro = False  # the macro mac(x, y='-') is defined

    def pick(self, *options):
        return self.r.choice(options)

    # --- expressions ---------------------------------------------------

    def string(self, d: int = 0) -> str:
        options = ["lit", "lit", "field", "index", "unset"]
        if self.loop:
            options += ["item", "item"]
        if [v for v, k in self.vars.items() if k == "str"]:
            options.append("var")
        if [a for a, k in self.ns.items() if k == "str"]:
            options.append("ns")
        if d < 2:
            options += ["add", "cond", "trim", "char", "strip", "split", "tostr", "tilde",
                        "andor"]
        if self.macro:
            options += ["macro"]
        kind = self.r.choice(options)
        if kind == "macro":  # its arguments: a message's field, a literal, undefined, ...
            safe = ["m.content", "m.role"] if self.loop else []
            x = self.pick(self.string(d + 1), *safe, "'a'", "u", "none")
            return self.pick(f"mac({x})", f"mac({x}, {self.string(d + 1)})",
                             f"mac(y={self.pick(*safe, 'u', 'none')}, x={x})")
        if kind == "char":  # of a string its code point, a slice, an attribute (undefined)
            base = self.pick(*(["m.content", "m.role"] if self.loop else []),
                             "messages[0].content", "'aé🙂'", "''", "u", "none")
            key = self.pick(0, 1, -1, -4, self.integer(d + 1), "'text'")
            if self.r.random() < 0.3:
                a, b = (self.pick("", "", 1, -2, "none", self.integer(d + 1)) for _ in "ab")
                return f"{base if base != 'none' else 'u'}[{a}:{b}]"  # (of none: see emit)
            return self.pick(f"{base}[{key}]", f"{base}.text")
        if kind == "strip":  # str.strip / lstrip / rstrip (of whitespace, of characters)
            base = self.pick(*(["m.content", "m.role"] if self.loop else []),
                             "messages[0].content", "' a\\n'", "u", "none")
            arg = self.pick("", "'\\n'", "' a'", "none")
            return f"{base}.{self.pick('strip', 'lstrip', 'rstrip')}({arg})"
        if kind == "split":  # str.split(sep)[k]: a piece (out of range undefined)
            base = self.pick(*(["m.content", "m.role"] if self.loop else []),
                             "messages[0].content", "'a b  a'", "u", "none",
                             "m.content.split(' ')[-1]" if self.loop else "'xax'")
            sep = self.pick("'a'", "' '", "'\\n'", "'aa'")
            return f"{base}.split({sep})[{self.pick(0, -1, 1, -2, self.integer(d + 1))}]"
        if kind == "tostr":  # Jinja's string filter (of a string, none, undefined, a bool, an int)
            x = self.pick(self.string(d + 1), self.string(d + 1), f"({self.boolean(d + 1, True)})",
                          f"({self.integer(d + 1)})")
            return f"({x} | string)"
        if kind == "tilde":  # Jinja's ~ (of a string, none, undefined, a bool, an int)
            x = self.pick(self.string(d + 1), "none", "u", f"({self.boolean(d + 1, True)})",
                          self.integer(d + 1))
            return f"({self.string(d + 1)} ~ {x})"
        if kind == "trim":
            return f"({self.string(d + 1)} | trim)"
        if kind == "lit":
            return repr(self.pick("", "a", "<s>", " x ", "user"))
        if kind == "unset":  # a name the template does not set: undefined
            return self.pick("custom_tools", "u")
        if kind == "item":
            return f"m.{self.pick('role', 'content', 'role', 'reasoning_content')}"
        if kind == "field":
            return f"messages[{self.pick(0, 1, -1)}]." \
                f"{self.pick('role', 'content', 'reasoning_content')}"
        if kind == "index":
            return f"messages[{self.integer(d + 1)}].role"
        if kind == "var":
            return self.pick(*[v for v, k in self.vars.items() if k == "str"])
        if kind == "ns":
            return "ns." + self.pick(*[a for a, k in self.ns.items() if k == "str"])
        if kind == "andor":  # Jinja's and / or of strings: an operand
            return f"({self.string(d + 1)} {self.pick('and', 'or')} {self.string(d + 1)})"
        if kind == "cond":
            other = "" if self.r.random() < 0.2 else f" else {self.string(d + 1)}"
            return f"({self.string(d + 1)} if {self.boolean(d + 1)}{other})"
        return f"({self.string(d + 1)} + {self.string(d + 1)})"

    def integer(self, d: int = 0) -> str:
        options = ["lit", "len"]
        if self.loop:
            options += ["loop", "loop"]
        if [a for a, k in self.ns.items() if k == "int"]:
            options.append("ns")
        if d < 2:
            options += ["add", "sub", "cond", "mod", "neg", "int", "andor", "mul", "bool"]
        kind = self.r.choice(options)
        if kind == "int":  # Jinja's int of an int, a bool, a string (a field)
            r = self.r.random()
            if r < 0.3:
                msg = self.pick("m" if self.loop else "messages[0]", "messages[1]")
                return f"({msg}.{self.pick('content', 'reasoning_content', 'role')} | int)"
            x = self.integer(d + 1) if r < 0.65 else self.boolean(d + 1, plain=True)
            return f"(({x}) | int)"
        if kind == "lit":
            return str(self.pick(0, 1, 2, 3))
        if kind == "len":  # of the messages, of a field (a string: its code points)
            field = self.pick("content", "reasoning_content", "role")
            msg = self.pick("m" if self.loop else "messages[0]", "messages[1]")
            return self.pick("(messages | length)", f"({msg}.{field} | length)")
        if kind == "loop":
            return "loop." + self.pick("index0", "index", "length", "revindex0", "revindex")
        if kind == "ns":
            return "ns." + self.pick(*[a for a, k in self.ns.items() if k == "int"])
        if kind == "andor":  # of ints: an operand
            return f"({self.integer(d + 1)} {self.pick('and', 'or')} {self.integer(d + 1)})"
        if kind == "cond":
            return f"({self.integer(d + 1)} if {self.boolean(d + 1)} else {self.integer(d + 1)})"
        if kind == "mod":  # Python's (by a negative int, by 0: fails)
            divisor = self.pick(2, 3, -2, self.integer(d + 1), f"(0 - {self.integer(d + 1)})")
            return f"({self.integer(d + 1)} % {divisor})"
        if kind == "bool":  # Python's int 1 / 0 of a bool
            return f"({self.boolean(d + 1, plain=True)})"
        if kind == "mul":  # (by a small factor: within 32 bits)
            return f"({self.integer(d + 1)} * {self.pick(2, -3, 0, '(messages | length)')})"
        if kind == "neg":
            return f"(-{self.integer(d + 1)})"
        op = "+" if kind == "add" else "-"
        return f"({self.integer(d + 1)} {op} {self.integer(d + 1)})"

    def boolean(self, d: int = 0, plain: bool = False) -> str:
        """A condition (*plain*: a bool, not and / or / a string's truth,
        whose value is an operand)."""
        options = ["streq", "streq", "intcmp", "test", "agp", "in", "affix"]
        if self.loop:
            options += ["first"]
        if [a for a, k in self.ns.items() if k == "bool"]:
            options.append("ns")
        if d < 2:
            options += ["not", "andor"] if plain else ["and", "or", "not", "truth"]
        kind = self.r.choice(options)
        if kind == "streq":
            return f"{self.string(d + 1)} {self.pick('==', '!=')} {self.string(d + 1)}"
        if kind == "intcmp":
            op = self.pick("==", "!=", "<", ">", "<=", ">=")
            return f"{self.integer(d + 1)} {op} {self.integer(d + 1)}"
        if kind == "test":
            test = self.pick("defined", "not defined", "none", "string", "iterable",
                             "mapping")
            if self.r.random() < 0.15:  # of an int, of the messages, of loop
                x = self.pick(self.integer(d + 1), "messages", "messages[1]",
                              "loop" if self.loop else "none",
                              "(messages | selectattr('role', 'equalto', 'u') | list)")
                return f"{x} is {self.pick('iterable', 'not iterable', 'mapping', 'number')}"
            return f"{self.string(d + 1)} is {test}"
        if kind == "in":  # a key in a message, a substring, (not) in
            op = self.pick("in", "not in")
            if self.r.random() < 0.2:  # of a list of constants
                items = ", ".join(self.pick("'u'", "'a'", "''", "none", "1", "true")
                                  for _ in range(self.r.randint(1, 3)))
                lst = f"[{items}]" if self.r.random() < 0.7 else f"({items},)"
                return f"{self.pick(self.string(d + 1), self.integer(d + 1))} {op} {lst}"
            if self.r.random() < 0.5:
                return f"{self.string(d + 1)} {op} {self.string(d + 1)}"
            key = self.pick("'role'", "'content'", "'tool_calls'", "1", "none")
            obj = self.pick("m" if self.loop else "messages[0]", "messages[0]",
                            "messages[-1]", f"messages[{self.integer(d + 1)}]")
            return f"{key} {op} {obj}"
        if kind == "affix":  # str.startswith / endswith
            base = self.pick(*(["m.content", "m.role"] if self.loop else []),
                             "messages[-1].content", "'ab'", "u")
            arg = self.pick("''", "'a'", "'b'", "'<s>'")
            return f"{base}.{self.pick('startswith', 'endswith')}({arg})"
        if kind == "agp":
            return "add_generation_prompt"
        if kind == "first":
            return "loop." + self.pick("first", "last")
        if kind == "ns":
            return "ns." + self.pick(*[a for a, k in self.ns.items() if k == "bool"])
        if kind == "andor":  # of plain bools: a bool
            a, b = (self.boolean(d + 1, plain=True) for _ in "ab")
            return f"(({a}) {self.pick('and', 'or')} ({b}))"
        if kind == "not":
            return f"not ({self.boolean(d + 1)})"
        if kind == "truth":
            return f"({self.string(d + 1)})"
        return f"({self.boolean(d + 1)} {kind} {self.boolean(d + 1)})"

    # --- statements ----------------------------------------------------

    def block(self, n: int) -> str:
        return "".join(self.stmt() for _ in range(n))

    def stmt(self) -> str:
        options = ["text", "out", "out", "if"]
        if self.depth < 2 and not self.loop:
            options += ["for", "for"]
        if self.loop:
            options += ["setattr", "ctl"]
        if not self.loop and self.depth == 0:
            options += ["set"]
        if self.depth < 2:
            options += ["raise", "narrow"]
        kind = self.r.choice(options)
        if kind == "text":
            return self.pick("A", " ", "\n", "<|x|>")
        if kind == "out":
            if self.r.random() < 0.2:  # transformers' tojson (of an output's value only)
                x = self.pick(self.string(1), self.boolean(1, plain=True), "none")
                opts = self.pick("", "", "(indent=4)", "(sort_keys=true)")
                if self.r.random() < 0.4:  # an operand of its a + b
                    return f"{{{{ {self.string(1)} + ({x}) | tojson{opts} + {self.string(1)} }}}}"
                return f"{{{{ ({x}) | tojson{opts} }}}}"
            if self.r.random() < 0.15:  # an int: its decimal
                return f"{{{{ {self.integer()} }}}}"
            return f"{{{{ {self.string()} }}}}"
        if kind == "raise":
            return f"{{% if {self.boolean()} %}}{{{{ raise_exception('no') }}}}{{% endif %}}"
        if kind == "set" and self.r.random() < 0.2:  # a selection of the messages, unread
            test = self.pick("'equalto', 'u'", "'equalto', 'a'", "'none'", "'defined'", "")
            sel = f"messages{self.pick('', '[1:]')} | {self.pick('selectattr', 'rejectattr')}"
            listed = self.r.random() < 0.5
            text = f"{{% set s = {sel}('{self.pick('role', 'content', 'x')}'" \
                   f"{', ' + test if test else ''}){' | list' if listed else ''} %}}"
            if listed and self.r.random() < 0.6:  # read: its length, truth, an item
                k = self.pick("0", "1", "-1", "-2")
                text += (f"{{{{ s | length }}}}{{% if s %}}+{{% endif %}}"
                         f"{{% if s[{k}] is defined %}}{{{{ s[{k}].role }}}}{{% endif %}}")
            return text
        if kind == "set":
            name = self.pick("v", "w")
            if name in self.vars:
                return ""
            text = f"{{% set {name} = {self.string()} %}}"
            self.vars[name] = "str"
            return text
        if kind == "setattr":
            if not self.ns:
                return ""
            attr = self.pick(*self.ns)
            kind = self.ns[attr]
            if kind == "str":  # a string grows (the translation: by appending only)
                value = f"ns.{attr} + {self.string(1)}"
            else:
                value = self.integer() if kind == "int" else self.boolean(plain=True)
                if kind == "int" and self.r.random() < 0.5:  # a counter (an induction variable)
                    c = self.pick(1, 2, 3)
                    value = self.pick(f"ns.{attr} + {c}", f"{c} + ns.{attr}", f"ns.{attr} - {c}")
            return f"{{% set ns.{attr} = {value} %}}"
        if kind == "narrow":  # a field's kind tested, used where it is undefined
            field = f"m.{self.pick('role', 'content')}" if self.loop and self.r.random() < 0.5 \
                else f"messages[{self.pick(0, 1, -1)}].{self.pick('role', 'content')}"
            test = self.pick("string", "defined", "not string", "not defined", "iterable")
            use = f"{{{{ {field}{self.pick('[0]', '.text', '[0].text')} }}}}"
            self.depth += 1
            try:
                string, other = f"{{{{ {field} }}}}{self.block(1)}", f"{self.block(1)}{use}"
            finally:
                self.depth -= 1
            if test.startswith("not"):
                string, other = other, string
            cond = f"{field} is {test}"
            obj, _, name = field.rpartition(".")
            if obj == "m" and test in ("defined", "not defined") and self.r.random() < 0.5:
                cond = f"'{name}' {test[:-7]}in m"  # the field in the for's message
            return f"{{% if {cond} %}}{string}{{% else %}}{other}{{% endif %}}"
        if kind == "ctl":
            return f"{{% if {self.boolean()} %}}{{% {self.pick('break', 'continue')} %}}" \
                   "{% endif %}"
        self.depth += 1
        try:
            if kind == "if":
                text = f"{{% if {self.boolean()} %}}{self.block(2)}"
                if self.r.random() < 0.4:
                    text += f"{{% elif {self.boolean()} %}}{self.block(1)}"
                if self.r.random() < 0.5:
                    text += f"{{% else %}}{self.block(1)}"
                return text + "{% endif %}"
            self.loop += 1
            target = self.pick("messages", "messages", "messages[1:]", "messages[::-1]",
                               "messages[1:][::-1]",
                               # (a string's characters: m a character)
                               self.pick("messages[0].content", "messages[-1].role", "'a\u00e9'"))
            text = f"{{% for m in {target} %}}{self.block(3)}{{% endfor %}}"
            self.loop -= 1
            return text
        finally:
            self.depth -= 1

    def macro_body(self, n: int, d: int = 0) -> str:
        """The body of mac(x, y): texts, its parameters, ifs on them."""
        out = ""
        for _ in range(n):
            kind = self.pick("text", "x", "x", "y", "if" if d < 2 else "x",
                             "set" if not d else "y")
            if kind == "set":  # a parameter or a local set (straight-line), then read
                value = self.pick("x", "(x | string) + '.'", "'k'")
                target = self.pick("y", "z")
                out += f"{{% set {target} = {value} %}}{{{{ {target} }}}}"
            elif kind == "text":
                out += self.pick("<", "|", "ab", " ")
            elif kind in ("x", "y"):
                out += f"{{{{ {kind} }}}}"
            else:
                test = self.pick("x is string", "x is defined", "x is none", "x == 'a'", "y",
                                 "x is iterable and x is not mapping", "not x")
                orelse = f"{{% else %}}{self.macro_body(2, d + 1)}" if self.r.random() < 0.6 \
                    else ""
                out += f"{{% if {test} %}}{self.macro_body(2, d + 1)}{orelse}{{% endif %}}"
        return out

    def template(self) -> str:
        head = ""
        if self.r.random() < 0.7:
            self.ns = {"s": "str", "n": "int", "f": "bool"}
            head = "{% set ns = namespace(s='', n=0, f=false) %}"
            if self.r.random() < 0.3:  # attributes set after namespace(), read before
                head = ("{% set ns = namespace() %}{{ ns.n is defined }}{{ ns.f }}"
                        "{% set ns.s = '' %}{% set ns.n = 0 %}{% set ns.f = false %}")
        if self.r.random() < 0.3:
            self.macro = True
            head += f"{{% macro mac(x, y='-') %}}{self.macro_body(3)}{{% endmacro %}}"
        return head + self.block(4)


def test_generator_varies():
    assert len({_Gen(s).template() for s in SEEDS}) == len(SEEDS)


def test_translated_share():
    taken = 0
    for seed in SEEDS:
        try:
            translate("tok", _Gen(seed).template(), None)
            taken += 1
        except TemplateUnsupported:
            pass
    assert taken >= MIN_TRANSLATED * len(SEEDS)


@pytest.mark.parametrize("seed", SEEDS)
def test_chat_differential(chat, seed):  # noqa: F811  (the fixture)
    template = _Gen(seed).template()
    try:
        render = chat(template)
    except UnsupportedError:
        pytest.skip("refused")
    for messages in CONVERSATIONS:
        for agp in (False, True):
            assert render(messages, agp=agp) == _reference(template, messages, agp), \
                (template, messages, agp)

"""The chat template: its Jinja, as transformers renders it
(``apply_chat_template``), translated to C.

The template is parsed with jinja2 under transformers' settings
(``trim_blocks``, ``lstrip_blocks``, loop controls, the ``generation`` tag),
so the whitespace of the text between the tags is the one transformers
renders.  Every expression gets a type at translation time:

* ``str``: a C ``struct <p>_v`` (bytes and a kind: undefined, none or
  string): message fields, string literals, the special tokens;
* ``cat``: a string of parts (``a + b``; a variable set to one: a C array
  of ``struct <p>_v``, its parts after the value empty), no dynamic memory:
  the parts point into the messages and literals; the kind is the first
  part's, the other parts are strings;
* ``bool``, ``int``: C ``bool`` / ``long`` expressions;
* ``msgs``: the messages from an index on; ``msg``: one message (its index);
* ``loop``: the ``loop`` of a ``for`` over the messages.

What the translation does not know yet raises :class:`TemplateUnsupported`
naming it.  The generated C collects the messages in caller buffers (no
dynamic memory) and renders them on request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension, loopcontrols

# The message fields the C API stores, in the order of its arrays.
FIELDS = ("role", "content")
# tokenizer_config.json keys transformers passes as template variables
# (special_tokens_map).
SPECIAL_VARS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token",
                "mask_token")

_LITERAL_MAX = 4000  # bytes per C string literal (C99 guarantees 4095)


class TemplateUnsupported(Exception):
    """A construct of the template the translation does not support yet."""


class _Generation(Extension):
    """transformers' ``{% generation %}`` tag: renders its body (it only
    marks the assistant's tokens)."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(lineno)


_ENV = jinja2.Environment(trim_blocks=True, lstrip_blocks=True,
                          extensions=[_Generation, loopcontrols])


def select_template(config: dict | None, jinja: str | None) -> str | None:
    """The template transformers uses for a conversation without tools:
    *jinja* (the model's ``chat_template.jinja``) if not empty, else the
    config's ``chat_template`` (of a list of named templates the one named
    ``default``)."""
    if jinja:
        return jinja
    template = (config or {}).get("chat_template")
    if isinstance(template, list):
        template = {t["name"]: t["template"] for t in template}.get("default")
    return template or None


# The variables transformers always passes, none without tools (the C API
# has none) or documents.
PASSED_VARS = ("tools", "documents")

_SEG = "\0seg "  # a line: the read of a segment of a growing string (see _put_acc)


@dataclass
class _Frame:
    insert: int  # index into the lines: where the scope's variables are initialized
    indent: int = 1
    sure: dict[str, bool] = field(default_factory=dict)
    branches: list[set[str]] = field(default_factory=list)


@dataclass
class _T:
    """A typed expression: *kind* (see the module) and its C code."""

    kind: str
    c: str
    loop: dict | None = None  # kind "loop": the C names of its counters
    data: bytes | None = None  # a string known when translating: its bytes
    parts: list[_T] | None = None  # kind "cat": its parts (kind str)
    known: int | None = None  # kind "str": its kind when known (0 undefined, 1 none)


def c_string(data: bytes) -> str:
    """*data* as a C string literal: printable ASCII as is (``"``, ``\\``
    and ``?`` escaped, no trigraphs), all else as three-digit octal."""
    out = []
    for b in data:
        ch = chr(b)
        if ch in '"\\?':
            out.append("\\" + ch)
        elif 0x20 <= b < 0x7F:
            out.append(ch)
        else:
            out.append(f"\\{b:03o}")
    return '"' + "".join(out) + '"'


class _Compiler:
    def __init__(self, prefix: str, config: dict | None):
        self.p = prefix
        self.lines: list[str] = []
        self.helpers: set[str] = set()
        self.depth = 0  # nesting of for loops (names of their counters)
        self.loops = 0  # most for loops nested
        self.indent = 1
        self.scopes: list[dict[str, _T]] = [self._globals(config)]
        # Per scope (the template, a for body): the line its variables are
        # initialized at, which are surely set (bool, int and the messages
        # have no undefined value) and the names surely set in the open
        # branches of an if (a list per if level).
        self.frames: list[_Frame] = [_Frame(0)]
        self.decls: list[str] = []  # C declarations of the variables
        self.assigned: set[str] = set()  # the names the template sets
        self.ropes: set[str] = set()  # the names set to a "cat" somewhere
        self.ints: set[str] = set()  # the names set to int expressions only
        self.parts: dict[str, int] = {}  # per cat variable: most parts so far
        # Namespaces (set at the top level only): per name its attributes,
        # each a C variable (kind bool, int, str) or kind "acc", a string
        # that only grows (set ns.a = ns.a + ...), see _append.
        self.ns: dict[str, dict[str, _T]] = {}
        self.accs: set[tuple[str, str]] = set()  # (namespace, attribute) of kind acc
        # Per acc: its value after its initial string, in program order:
        # ("local", C array, parts) of an append at the top level, ("slots",
        # loop, columns) of the appends in a for over the messages (per
        # message i, msgs[i].r[column]).
        self.segments: dict[tuple[str, str], list] = {}
        self.slots = 0  # columns r[] of a message (K)
        self.loop_id = 0  # the for loop over the messages at the top level
        self.j = False  # the counter j is used
        self.markers: dict[int, tuple] = {}  # a read of a segment: see _put_acc

    # --- names ---------------------------------------------------------

    def _globals(self, config: dict | None) -> dict[str, _T]:
        names = {"messages": _T("msgs", "0"),
                 "add_generation_prompt": _T("bool", "add_generation_prompt"),
                 "raise_exception": _T("raise", "")}
        for var in PASSED_VARS:
            names[var] = self._none()
        # From the config only: transformers' special_tokens_map is the
        # config's as well for the models of the report (it checks the
        # prompts); a token only tokenizer.json names is undefined here.
        for var in SPECIAL_VARS:
            value = (config or {}).get(var)
            if isinstance(value, dict):
                value = value.get("content")
            if isinstance(value, str):
                names[var] = self._literal(value)
            # else: transformers does not pass it: undefined
        return names

    def _lookup(self, name: str) -> _T:
        for scope, frame in zip(reversed(self.scopes), reversed(self.frames)):
            if name in scope:
                if scope[name].kind not in ("str", "cat") and not frame.sure.get(name, True):
                    raise TemplateUnsupported(f"variable {name} maybe not set")
                return scope[name]
        # A special token the config does not name, a variable before (or
        # without) its set: undefined.
        if name in SPECIAL_VARS or name in self.assigned:
            return self._undefined()
        raise TemplateUnsupported(f"variable {name}")

    # --- expressions ---------------------------------------------------

    def _undefined(self) -> _T:
        return _T("str", f"(struct {self.p}_v){{0, 0, 0}}", known=0)

    def _none(self) -> _T:
        return _T("str", f"(struct {self.p}_v){{0, 0, 1}}", known=1)

    def _literal(self, value: str) -> _T:
        data = value.encode("utf-8")
        if len(data) > _LITERAL_MAX:
            raise TemplateUnsupported("string literal longer than 4000 bytes in an expression")
        return _T("str", f"(struct {self.p}_v){{{c_string(data)}, {len(data)}, 2}}",
                  data=data)

    def expr(self, node: nodes.Node) -> _T:
        method = getattr(self, f"_expr_{type(node).__name__}", None)
        if method is None:
            raise TemplateUnsupported(f"expression {type(node).__name__}")
        return method(node)

    def _expr_Const(self, node: nodes.Const) -> _T:
        v = node.value
        if isinstance(v, bool):
            return _T("bool", "true" if v else "false")
        if isinstance(v, int):
            if not -(2**31) < v < 2**31:  # long has 32 bits at least
                raise TemplateUnsupported(f"integer {v} outside of 32 bits")
            return _T("int", f"{v}L")
        if isinstance(v, str):
            return self._literal(v)
        if v is None:  # none: only from the template (transformers drops None fields)
            return self._none()
        raise TemplateUnsupported(f"constant {type(v).__name__}")

    def _expr_Name(self, node: nodes.Name) -> _T:
        t = self._lookup(node.name)
        if t.kind == "cat" and t.parts is None:  # a variable: its parts so far
            return _T("cat", t.c, parts=[_T("str", f"{t.c}[{i}]")
                                         for i in range(self.parts[t.c])])
        return t

    @staticmethod
    def _operands(node: nodes.Add) -> list[nodes.Node]:
        parts: list[nodes.Node] = []
        stack: list[nodes.Node] = [node]
        while stack:
            n = stack.pop()
            if isinstance(n, nodes.Add):
                stack += [n.right, n.left]
            else:
                parts.append(n)
        return parts

    def _addends(self, node: nodes.Add) -> list[_T]:
        return [self.expr(part) for part in self._operands(node)]

    def _intlike(self, node: nodes.Node) -> bool:
        """*node* is of ints only: int constants, loop counters, lengths,
        variables set to such only (self.ints), sums of them."""
        if isinstance(node, (nodes.Add, nodes.Sub)):
            return self._intlike(node.left) and self._intlike(node.right)
        if isinstance(node, nodes.Const):
            return type(node.value) is int
        if isinstance(node, nodes.Name):
            return node.name in self.ints
        if isinstance(node, nodes.Getattr):
            return isinstance(node.node, nodes.Name) and node.node.name == "loop"
        return isinstance(node, nodes.Filter) and node.name == "length"

    def _expr_Sub(self, node: nodes.Sub) -> _T:
        """``a - b`` of ints: each a count or a literal below 2^28 (no + or
        -), so the difference stays below 2^29 (see _expr_Add)."""
        operands = [node.left, node.right]
        a, b = (self.expr(x) for x in operands)
        if a.kind != "int" or b.kind != "int":
            raise TemplateUnsupported(f"- of {a.kind} and {b.kind}")
        if any(isinstance(x, (nodes.Add, nodes.Sub, nodes.Neg)) or isinstance(x, nodes.Const)
               and abs(x.value) >= 2**28 for x in operands):
            raise TemplateUnsupported("- of ints other than counts and literals below 2^28")
        return _T("int", f"({a.c} - {b.c})")

    def _expr_Add(self, node: nodes.Add) -> _T:
        """``a + b``: of ints their sum; of strings a "cat" of their parts,
        each checked to be a string (else Jinja's error: the error flag)."""
        typed = self._addends(node)
        if all(t.kind == "int" for t in typed):
            # No overflow of a long (32 bits at least): a count of messages
            # is below 2^28 (each takes more than 16 bytes), so are the
            # literals, at most 4 operands (a difference: below 2^29).
            if len(typed) > 4 or any(isinstance(a, nodes.Const) and abs(a.value) >= 2**28
                                     for a in self._operands(node)):
                raise TemplateUnsupported("+ of ints beyond 4 operands below 2^28")
            return _T("int", "(" + " + ".join(t.c for t in typed) + ")")
        parts = []
        for t in typed:
            if t.kind not in ("str", "cat"):
                raise TemplateUnsupported(f"+ of {t.kind}")
            first, *rest = t.parts if t.kind == "cat" else [t]
            if first.data is None:
                self.helpers.add("s")
                first = _T("str", f"{self.p}_s(&o, {first.c})")
            parts += [first, *rest]
        return _T("cat", "", parts=parts)

    def _key(self, node: nodes.Node) -> str | None:
        if isinstance(node, nodes.Getattr):
            return node.attr
        if isinstance(node.arg, nodes.Const) and isinstance(node.arg.value, str):
            return node.arg.value
        return None

    def _expr_Getattr(self, node: nodes.Node) -> _T:
        obj = self.expr(node.node)
        key = self._key(node)
        if obj.kind == "ns" and isinstance(node, nodes.Getattr):
            attrs = self.ns[obj.c]
            if key not in attrs:  # Jinja: undefined
                return self._undefined()
            return attrs[key]
        if obj.kind == "msg" and key is not None:
            if key not in FIELDS:  # the C API sets none of the others: undefined
                if re.fullmatch(r"i\d+", obj.c):  # a for's message: in range
                    return self._undefined()
                self.helpers.add("nofield")
                return _T("str", f"{self.p}_nofield(st, &o, {obj.c})")
            self.helpers.add("field")
            return _T("str", f"{self.p}_field(st, &o, {obj.c}, {FIELDS.index(key)})")
        if obj.kind == "msgs" and isinstance(node, nodes.Getitem):
            return self._msgs_item(obj, node.arg)
        if obj.kind == "loop" and isinstance(node, nodes.Getattr):
            i, start = obj.loop["i"], obj.loop["start"]
            attrs = {
                "index0": f"(long)({i} - {start})", "index": f"(long)({i} - {start} + 1)",
                "length": f"(long)(st->n - {start})",
                "revindex0": f"(long)(st->n - 1 - {i})", "revindex": f"(long)(st->n - {i})",
            }
            if node.attr in attrs:
                return _T("int", attrs[node.attr])
            if node.attr == "first":
                return _T("bool", f"({i} == {start})")
            if node.attr == "last":
                return _T("bool", f"({i} + 1 == st->n)")
            raise TemplateUnsupported(f"loop.{node.attr}")
        arg = getattr(node, "arg", None)
        what = (key if key is not None else repr(arg.value) if isinstance(arg, nodes.Const)
                else type(arg).__name__)
        raise TemplateUnsupported(f"[{what}] of {obj.kind}")

    _expr_Getitem = _expr_Getattr

    def _msgs_item(self, obj: _T, arg: nodes.Node) -> _T:
        """``messages[k]`` (a message: its index, st->n when out of range,
        undefined in Jinja) and ``messages[k:]``."""
        def const(node):  # an int constant (-k parses as Neg(k))
            sign = ""
            if isinstance(node, nodes.Neg):
                node, sign = node.node, "-"
            if isinstance(node, nodes.Const) and type(node.value) is int:
                return sign + self._expr_Const(node).c if node.value else "0L"
            return None
        if isinstance(arg, nodes.Slice):
            start = const(arg.start) if arg.start is not None else "0L"
            if (start is None or start.startswith("-") or arg.stop is not None
                    or arg.step is not None):
                raise TemplateUnsupported("slice of the messages other than [k:], k >= 0")
            self.helpers.add("from")
            return _T("msgs", f"{self.p}_from(st, {obj.c}, {start})")
        k = const(arg)
        if k is None:
            t = self.expr(arg)
            if t.kind != "int":
                raise TemplateUnsupported(f"index of the messages of {t.kind}")
            k = t.c
        self.helpers.add("at")
        return _T("msg", f"{self.p}_at(st, {obj.c}, {k})")

    def _expr_Filter(self, node: nodes.Filter) -> _T:
        if node.name == "length" and not node.args and not node.kwargs:
            t = self.expr(node.node)
            if t.kind == "msgs":
                return _T("int", f"(long)(st->n - {t.c})")
            raise TemplateUnsupported(f"filter length of {t.kind}")
        if node.name == "tojson" and not node.args and set(
                k.key for k in node.kwargs) <= {"indent"}:
            t = self.expr(node.node)
            if t.kind == "str" and t.known == 1:
                return self._literal("null")
            if t.kind == "str" and t.known == 0:  # not serializable: Jinja's error
                self.helpers.add("s")
                return _T("str", f"{self.p}_s(&o, {t.c})")
            raise TemplateUnsupported(f"filter tojson of {t.kind}")
        raise TemplateUnsupported(f"filter {node.name}")

    def truth(self, node: nodes.Node) -> str:
        """C condition: *node*'s value is true in Jinja."""
        t = self.expr(node)
        if t.kind in ("bool", "cond"):
            return t.c
        if t.kind == "int":
            return f"({t.c} != 0)"
        if t.kind == "str" and t.known is not None:  # undefined, none: false
            return "false"
        if t.kind == "str":
            self.helpers.add("true")
            return f"{self.p}_true({t.c})"
        if t.kind == "cat":  # a string: one part not empty
            return f"({t.parts[0].c}.k == 2 && ({' || '.join(f'{x.c}.n != 0' for x in t.parts)}))"
        if t.kind == "msgs":
            return f"(st->n > {t.c})"
        if t.kind == "msg":  # a dict, not empty; undefined out of range
            return f"({t.c} < st->n)"
        raise TemplateUnsupported(f"truth value of {t.kind}")

    # A truth value known when translating is folded ("true" / "false"):
    # the branches it rules out are not translated (tools: none).
    def _expr_Not(self, node: nodes.Not) -> _T:
        c = self.truth(node.node)
        return _T("bool", {"true": "false", "false": "true"}.get(c, f"!{c}"))

    # Jinja's `and` / `or` give an operand, not a bool: kind "cond", only
    # its truth value is known (a condition, not a value to print or compare).
    # The right operand is not evaluated (nor translated) when the left
    # decides.
    def _expr_And(self, node: nodes.And) -> _T:
        left = self.truth(node.left)
        if left == "false":
            return _T("cond", "false")
        right = self.truth(node.right)
        return _T("cond", right if left == "true" else f"({left} && {right})")

    def _expr_Or(self, node: nodes.Or) -> _T:
        left = self.truth(node.left)
        if left == "true":
            return _T("cond", "true")
        right = self.truth(node.right)
        return _T("cond", right if left == "false" else f"({left} || {right})")

    def _expr_Compare(self, node: nodes.Compare) -> _T:
        if len(node.ops) != 1:
            raise TemplateUnsupported("chained comparison")
        op = node.ops[0].op
        a, b = self.expr(node.expr), self.expr(node.ops[0].expr)
        if op in ("eq", "ne") and a.kind == b.kind == "str":
            self.helpers.add("eq")
            c = f"{self.p}_eq({a.c}, {b.c})"
            return _T("bool", c if op == "eq" else f"!{c}")
        if op in ("eq", "ne") and {a.kind, b.kind} <= {"str", "cat"}:
            self.helpers.add("eq_cat")
            c = f"{self.p}_eq_cat({self._array(a)}, {self._array(b)})"
            return _T("bool", c if op == "eq" else f"!{c}")
        ops = {"eq": "==", "ne": "!=", "lt": "<", "lteq": "<=", "gt": ">", "gteq": ">="}
        if op in ops and a.kind == b.kind == "int":
            return _T("bool", f"({a.c} {ops[op]} {b.c})")
        if op in ("eq", "ne") and a.kind == b.kind == "bool":
            return _T("bool", f"({a.c} {ops[op]} {b.c})")
        raise TemplateUnsupported(f"comparison {op} of {a.kind} and {b.kind}")

    def _expr_Test(self, node: nodes.Test) -> _T:
        if node.args or node.kwargs:
            raise TemplateUnsupported(f"test {node.name} with arguments")
        t = self.expr(node.node)
        if t.kind in ("str", "cat"):
            kinds = {"defined": "!= 0", "undefined": "== 0", "none": "== 1", "string": "== 2"}
            if node.name in kinds and t.kind == "str" and t.known is not None:
                value = {"defined": t.known != 0, "undefined": t.known == 0,
                         "none": t.known == 1, "string": False}[node.name]
                return _T("bool", "true" if value else "false")
            if node.name in kinds:
                c = t.parts[0].c if t.kind == "cat" else t.c
                return _T("bool", f"({c}.k {kinds[node.name]})")
        elif t.kind == "acc" and node.name in ("defined", "undefined", "none", "string"):
            # A growing string: always a string.
            return _T("bool", "true" if node.name in ("defined", "string") else "false")
        elif t.kind == "msg" and node.name in ("defined", "undefined"):
            return _T("bool", f"({t.c} {'<' if node.name == 'defined' else '>='} st->n)")
        elif t.kind != "cond" and node.name in ("defined", "undefined", "none", "string"):
            # A bool, an int, the messages: defined, not none, not a string.
            return _T("bool", "true" if node.name == "defined" else "false")
        raise TemplateUnsupported(f"test {node.name} of {t.kind}")

    # --- statements ----------------------------------------------------

    def emit(self, line: str) -> None:
        self.lines.append("    " * self.indent + line)

    def block(self, body: list[nodes.Node]) -> None:
        self.indent += 1
        for node in body:
            self.stmt(node)
        self.indent -= 1

    def stmt(self, node: nodes.Node) -> None:
        method = getattr(self, f"_stmt_{type(node).__name__}", None)
        if method is None:
            raise TemplateUnsupported(f"statement {type(node).__name__}")
        method(node)

    def _stmt_Scope(self, node: nodes.Scope) -> None:
        for child in node.body:
            self.stmt(child)

    def _stmt_Output(self, node: nodes.Output) -> None:
        for child in node.nodes:
            self.output(child)

    def _put(self, data: bytes) -> None:
        self.helpers.add("put")
        for i in range(0, len(data), _LITERAL_MAX):
            chunk = data[i:i + _LITERAL_MAX]
            self.emit(f"{self.p}_put(&o, {c_string(chunk)}, {len(chunk)});")

    def output(self, node: nodes.Node) -> None:
        """Append *node*'s text (Jinja's ``str`` of its value)."""
        if isinstance(node, nodes.TemplateData):
            self._put(node.data.encode("utf-8"))
        elif isinstance(node, nodes.Const) and isinstance(node.value, str):
            self._put(node.value.encode("utf-8"))
        elif isinstance(node, nodes.Add):
            self._concat(node)
        elif (isinstance(node, nodes.Call) and isinstance(node.node, nodes.Name)
              and self._lookup(node.node.name).kind == "raise"):
            self.emit(f"return {self.p.upper()}_CHAT_ERROR;")
        else:
            t = self.expr(node)
            if t.data is not None:
                self._put(t.data)
            elif t.kind == "str":
                self.helpers.add("put_v")
                self.emit(f"{self.p}_put_v(&o, {t.c});")
            elif t.kind == "cat":  # a variable: its empty parts put nothing
                self._put_parts(t.parts)
            elif t.kind == "acc":
                self._put_acc(t)
            elif t.kind == "bool":
                self.helpers.add("put")
                self.emit(f'if ({t.c}) {self.p}_put(&o, "True", 4); '
                          f'else {self.p}_put(&o, "False", 5);')
            else:
                raise TemplateUnsupported(f"output of {t.kind}")

    def _concat(self, node: nodes.Add) -> None:
        """``a + b`` of strings: Python's ``+``; any other operand (none,
        undefined) raises an error in Jinja."""
        typed = self._addends(node)
        for t in typed:
            if t.kind not in ("str", "cat"):
                raise TemplateUnsupported(f"+ of {t.kind}")
        # All operands are checked before anything is written, as Jinja
        # evaluates the whole expression first (of a "cat" its first part).
        checks = [(t.parts[0] if t.kind == "cat" else t).c for t in typed
                  if (t.parts[0] if t.kind == "cat" else t).data is None]
        if checks:
            cond = " || ".join(f"{c}.k != 2" for c in checks)
            self.emit(f"if ({cond})")
            self.emit(f"    return {self.p.upper()}_CHAT_ERROR;")
        self._put_parts([x for t in typed for x in (t.parts if t.kind == "cat" else [t])])

    def _put_parts(self, parts: list[_T]) -> None:
        for t in parts:
            if t.data is not None:
                self._put(t.data)
            else:
                self.helpers.add("put_v")
                self.emit(f"{self.p}_put_v(&o, {t.c});")

    def _put_acc(self, t: _T) -> None:
        """Append a growing string: its initial string, then its segments
        so far (the slots of a later message are empty yet)."""
        key = tuple(t.c.split("."))
        self._put_parts(t.parts)
        for seg in self.segments.get(key, []):
            if seg[0] == "local":
                self._put_parts([_T("str", f"{seg[1]}[{k}]") for k in range(seg[2])])
                continue
            # Its columns are known once its loop is translated (an append
            # after this read): a marker, expanded by _source.
            self.j = True
            self.helpers.add("put_v")
            self.emit(f"{_SEG}{id(seg)}")
            self.markers[id(seg)] = seg

    def _array(self, t: _T) -> str:
        """A C array of *t*'s parts and their count (str: one)."""
        parts = t.parts if t.kind == "cat" else [t]
        return (f"(const struct {self.p}_v[]){{{', '.join(x.c for x in parts)}}}, "
                f"{len(parts)}")

    def _stmt_If(self, node: nodes.If) -> None:
        frame = self.frames[-1]
        sets = []

        def branch(body):
            frame.branches.append(set())
            self.block(body)
            sets.append(frame.branches.pop())

        # A test known false when translating: its branch is left out (not
        # translated); known true: it is the else, the rest is left out.
        else_ = node.else_
        live = []
        for test, body in [(node.test, node.body)] + [(e.test, e.body) for e in node.elif_]:
            c = self.truth(test)
            if c == "true":
                else_ = body
                break
            if c != "false":
                live.append((c, body))
        if not live:  # no test left: the else, if any, always
            if else_:
                self.emit("{")
                self.block(else_)
                self.emit("}")
            return
        for i, (c, body) in enumerate(live):
            self.emit(f"if ({c}) {{" if i == 0 else f"}} else if ({c}) {{")
            branch(body)
        if else_:
            self.emit("} else {")
            branch(else_)
        self.emit("}")
        # Set in every branch, else included: surely set after the if (in
        # the enclosing branch, if any).
        both = set.intersection(*sets) if else_ else set()
        if frame.branches:
            frame.branches[-1] |= both
        else:
            for name in both:
                frame.sure[name] = True

    def _stmt_Assign(self, node: nodes.Assign) -> None:
        """``{% set name = value %}``: a C variable of the scope (a for
        body: per iteration, starting with the outer value, as Jinja)."""
        if isinstance(node.target, nodes.NSRef):
            self._set_attr(node.target.name, node.target.attr, node.node)
            return
        if not isinstance(node.target, nodes.Name):
            raise TemplateUnsupported(f"set of {type(node.target).__name__}")
        name = node.target.name
        if (isinstance(node.node, nodes.Call) and isinstance(node.node.node, nodes.Name)
                and node.node.node.name == "namespace"):
            self._namespace(name, node.node)
            return
        t = self.expr(node.node)
        if name in self.ropes:
            self._assign_cat(name, t)
            return
        ctypes = {"str": (f"struct {self.p}_v", "{0, 0, 0}"), "bool": ("bool", "false"),
                  "int": ("long", "0"), "msgs": ("size_t", "0"), "msg": ("size_t", "0")}
        if t.kind not in ctypes:
            raise TemplateUnsupported(f"set of {t.kind}")
        scope, frame = self.scopes[-1], self.frames[-1]
        var = scope.get(name)
        if var is None or var.loop is not None or not var.c.startswith("v"):
            outer = self._outer(name)
            c = f"v{len(self.decls)}"
            # Zero (str: undefined) from the start: never read indeterminate.
            ctype, zero = ctypes[t.kind]
            self.decls.append(f"{ctype} {c} = {zero};")
            var = scope[name] = _T(t.kind, c)
            if outer is not None and outer.kind == t.kind:
                init = f"{c} = {outer.c};"
            elif t.kind == "str" and len(self.frames) > 1:  # per iteration
                init = f"{c} = (struct {self.p}_v){{0, 0, 0}};"
            elif t.kind == "str":
                init = ""  # the template's: undefined from the declaration
            else:
                init = None
            self._init(init)
            frame.sure[name] = init is not None
        elif var.kind != t.kind:
            raise TemplateUnsupported(f"variable {name} set to {var.kind} and {t.kind}")
        self.emit(f"{var.c} = {t.c};")
        if frame.branches:
            frame.branches[-1].add(name)
        else:
            frame.sure[name] = True

    def _namespace(self, name: str, call: nodes.Call) -> None:
        """``{% set ns = namespace(a=x, ...) %}``: at the top level only
        (set once, before all its uses), its attributes C variables."""
        if len(self.frames) > 1 or self.frames[0].branches:
            raise TemplateUnsupported("namespace in a for or if")
        if name in self.ns or call.args or call.dyn_args or call.dyn_kwargs:
            raise TemplateUnsupported(f"namespace {name} set twice or with arguments")
        self.ns[name] = attrs = {}
        for kw in call.kwargs:
            t = self.expr(kw.value)
            if (name, kw.key) in self.accs:
                if t.kind == "int":
                    raise TemplateUnsupported(f"namespace attribute {kw.key} of int set other "
                                              "than to counts")
                if t.data is None:
                    raise TemplateUnsupported(f"growing namespace attribute {kw.key} "
                                              "starting other than with a string")
                attrs[kw.key] = _T("acc", f"{name}.{kw.key}", parts=[t])
                continue
            attrs[kw.key] = var = self._attr_var(name, kw.key, t.kind)
            self.emit(f"{var.c} = {t.c};")
        self.scopes[0][name] = _T("ns", name)
        self.frames[0].sure[name] = True

    def _attr_var(self, name: str, attr: str, kind: str) -> _T:
        ctypes = {"str": (f"struct {self.p}_v", "{0, 0, 0}"), "bool": ("bool", "false"),
                  "int": ("long", "0")}
        if kind not in ctypes:
            raise TemplateUnsupported(f"namespace attribute {attr} of {kind}")
        c = f"v{len(self.decls)}"
        ctype, zero = ctypes[kind]
        self.decls.append(f"{ctype} {c} = {zero};")
        return _T(kind, c)

    def _set_attr(self, name: str, attr: str, value: nodes.Node) -> None:
        """``{% set ns.a = x %}``: the attribute keeps its kind; an int not
        from the namespace itself (bounded as a count, see _expr_Add)."""
        if name not in self.ns or self._lookup(name).kind != "ns":
            raise TemplateUnsupported(f"set of an attribute of {name}, not a namespace")
        attrs = self.ns[name]
        if (name, attr) in self.accs:
            self._append(name, attr, value)
            return
        if attr not in attrs:
            raise TemplateUnsupported(f"namespace attribute {attr} not in its namespace()")
        var = attrs[attr]
        t = self.expr(value)
        if t.kind != var.kind:
            raise TemplateUnsupported(f"namespace attribute {attr} set to {var.kind} "
                                      f"and {t.kind}")
        if t.kind == "int" and not self._intlike(value):  # a count: not from itself
            raise TemplateUnsupported(f"namespace attribute {attr} of int set other than "
                                      "to counts")
        self.emit(f"{var.c} = {t.c};")

    def _append(self, name: str, attr: str, value: nodes.Node) -> None:
        """``{% set ns.a = ns.a + x + ... %}``: a string that grows (kind
        acc).  At the top level (run once) its new parts go to an array; in
        a for over the messages to the columns of this statement of the
        current message, msgs[i].r[...] (owner: the caller's memory, as
        many as the messages), cleared before the loop."""
        key = (name, attr)
        ops = self._operands(value) if isinstance(value, nodes.Add) else []
        first = ops[0] if ops else None
        if not (isinstance(first, nodes.Getattr) and isinstance(first.node, nodes.Name)
                and (first.node.name, first.attr) == key and len(ops) > 1):
            raise TemplateUnsupported(f"growing namespace attribute {attr} set other than "
                                      "by appending")
        if self.depth > 1:
            raise TemplateUnsupported(f"growing namespace attribute {attr} in a nested for")
        if attr not in self.ns[name]:
            raise TemplateUnsupported(f"namespace attribute {attr} not in its namespace()")
        parts = []
        for t in (self.expr(op) for op in ops[1:]):
            if t.kind not in ("str", "cat"):
                raise TemplateUnsupported(f"+ of {t.kind}")
            head, *rest = t.parts if t.kind == "cat" else [t]
            if head.data is None:
                self.helpers.add("s")
                head = _T("str", f"{self.p}_s(&o, {head.c})")
            parts += [head, *rest]
        segs = self.segments.setdefault(key, [])
        if self.depth == 0:
            c = f"v{len(self.decls)}"
            self.decls.append(c)
            self.parts[c] = len(parts)
            segs.append(("local", c, len(parts)))
            self.helpers.add("cat")
            new = self._array(_T("cat", "", parts=parts))
            self.emit(f"{self.p}_cat({c}, {len(parts)}, {new});")
            return
        cols = list(range(self.slots, self.slots + len(parts)))
        self.slots += len(parts)
        self.j = True  # clears the columns
        segs[-1][2].extend(cols)  # the loop's segment, from _stmt_For
        for col, part in zip(cols, parts):
            self.emit(f"st->msgs[i0].r[{col}] = {part.c};")

    def _outer(self, name: str) -> _T | None:
        """The value of *name* in an enclosing scope, if surely set."""
        if not any(name in sc for sc in self.scopes):
            return None
        try:
            return self.expr(nodes.Name(name, "load"))
        except TemplateUnsupported:
            return None

    def _init(self, init: str | None) -> None:
        """Insert *init* at the start of the scope (a for body: every
        iteration)."""
        frame = self.frames[-1]
        if init:
            self.lines.insert(frame.insert, "    " * frame.indent + init)
            for f in self.frames:  # later insertion points move down
                if f.insert > frame.insert:
                    f.insert += 1
            frame.insert += 1

    def _assign_cat(self, name: str, t: _T) -> None:
        """Set a "cat" variable (an array of parts, as many as its longest
        value): the parts of *t*, the rest empty."""
        if t.kind not in ("str", "cat"):
            raise TemplateUnsupported(f"variable {name} set to cat and {t.kind}")
        scope, frame = self.scopes[-1], self.frames[-1]
        self.helpers.add("cat")
        var = scope.get(name)
        if var is None or var.kind != "cat":
            outer = self._outer(name)
            c = f"v{len(self.decls)}"
            self.decls.append(c)  # the size when all is translated
            self.parts[c] = 1
            var = scope[name] = _T("cat", c)
            if len(self.frames) > 1:  # per iteration: the outer value, or undefined
                src = outer if outer is not None and outer.kind in ("str", "cat") else \
                    _T("str", f"(struct {self.p}_v){{0, 0, 0}}")
                self.parts[c] = len(src.parts) if src.kind == "cat" else 1
                self._init(f"{self.p}_cat({c}, sizeof {c} / sizeof {c}[0], "
                           f"{self._array(src)});")
        parts = t.parts if t.kind == "cat" else [t]
        self.parts[var.c] = max(self.parts[var.c], len(parts))
        self.emit(f"{self.p}_cat({var.c}, sizeof {var.c} / sizeof {var.c}[0], "
                  f"{self._array(t)});")
        if frame.branches:
            frame.branches[-1].add(name)
        else:
            frame.sure[name] = True

    def _stmt_For(self, node: nodes.For) -> None:
        # Rendering is serial by nature (rule 9): the template's control
        # flow depends on each message and appends to one output in order,
        # so there is no data-parallel form; its copies are countable loops.
        it = self.expr(node.iter)
        if node.else_:  # also over undefined: its else would render
            raise TemplateUnsupported("for with else")
        if it.kind == "str" and it.known == 0:  # undefined: no items, not translated
            return
        if it.kind == "str" and it.known == 1:  # none: not iterable, Jinja's error
            self.emit(f"return {self.p.upper()}_CHAT_ERROR;")
            return
        if node.recursive or node.test is not None:
            raise TemplateUnsupported("for with recursive or if")
        if not isinstance(node.target, nodes.Name):
            raise TemplateUnsupported("for over a tuple")
        if it.kind != "msgs":
            raise TemplateUnsupported(f"for over {it.kind}")
        i = f"i{self.depth}"
        start = f"s{self.depth}"
        if self.depth == 0:  # a segment per string it grows, before any read
            self.loop_id += 1
            for a in node.find_all(nodes.Assign):
                key = (a.target.name, a.target.attr) if isinstance(a.target, nodes.NSRef) \
                    else None
                if key in self.accs and not any(seg[0] == "slots" and seg[1] == self.loop_id
                                                for seg in self.segments.get(key, [])):
                    self.segments.setdefault(key, []).append(("slots", self.loop_id, []))
        self.depth += 1
        self.loops = max(self.loops, self.depth)
        self.emit(f"{start} = {it.c};")
        self.emit(f"for ({i} = {start}; {i} < st->n; {i}++) {{")
        self.scopes.append({node.target.name: _T("msg", i),
                            "loop": _T("loop", "", {"i": i, "start": start})})
        self.frames.append(_Frame(len(self.lines), indent=self.indent + 1))
        self.block(node.body)
        self.frames.pop()
        self.scopes.pop()
        self.depth -= 1
        self.emit("}")

    def _stmt_Break(self, node: nodes.Break) -> None:
        self.emit("break;")

    def _stmt_Continue(self, node: nodes.Continue) -> None:
        self.emit("continue;")

    # --- the C code ----------------------------------------------------

    def translate(self, template: str) -> str:
        try:
            ast = _ENV.parse(template)
        except jinja2.TemplateSyntaxError as e:
            raise TemplateUnsupported(f"syntax error: {e}") from e
        sets = [a for a in ast.find_all(nodes.Assign) if isinstance(a.target, nodes.Name)]
        self.assigned = {a.target.name for a in sets}
        # A variable set to ints only (literals, loop counters, lengths and
        # their sums, such variables), the greatest such set; then a
        # variable set to another a + b (a "cat"; refused when it turns out
        # to be of ints), or to such a variable.
        self.ints = {a.target.name for a in sets}
        while True:
            fewer = {a.target.name for a in sets if not self._intlike(a.node)}
            if not fewer & self.ints:
                break
            self.ints -= fewer
        while True:
            more = {a.target.name for a in sets
                    if isinstance(a.node, nodes.Add) and not self._intlike(a.node)
                    or isinstance(a.node, nodes.Name) and a.node.name in self.ropes}
            if more <= self.ropes:
                break
            self.ropes |= more
        for a in ast.find_all(nodes.Assign):
            if isinstance(a.target, nodes.NSRef) and isinstance(a.node, nodes.Add):
                first = self._operands(a.node)[0]
                if (isinstance(first, nodes.Getattr) and isinstance(first.node, nodes.Name)
                        and (first.node.name, first.attr) == (a.target.name, a.target.attr)):
                    self.accs.add((a.target.name, a.target.attr))
        for node in ast.body:
            self.stmt(node)
        return self._source()

    def _source(self) -> str:
        p, P = self.p, self.p.upper()
        n = len(FIELDS)
        decls = [f"    size_t {', '.join(f'i{d}, s{d}' for d in range(self.loops))};"
                 ] if self.loops else []
        if self.j:
            decls.append("    size_t j;")
        decls += [f"    struct {p}_v {d}[{self.parts[d]}] = {{{{0, 0, 0}}}};" if d in self.parts
                  else f"    {d}" for d in self.decls]
        helpers = []
        if self.helpers & {"put", "put_v"}:
            helpers.append(f"""
static void {p}_put(struct {p}_out *o, const char *s, size_t n)
{{
    size_t i;
    if (o->n <= o->cap && n <= o->cap - o->n)
        for (i = 0; i < n; i++)
            o->p[o->n + i] = s[i];
    o->n = n <= (size_t)-1 - o->n ? o->n + n : (size_t)-1;
}}
""")
        if "put_v" in self.helpers:
            helpers.append(f"""
/* Jinja's str() of a string, none or undefined value. */
static void {p}_put_v(struct {p}_out *o, struct {p}_v v)
{{
    if (v.k == 2)
        {p}_put(o, v.p, v.n);
    else if (v.k == 1)
        {p}_put(o, "None", 4);
}}
""")
        if "eq" in self.helpers:
            helpers.append(f"""
/* Python's ==: undefined only equals undefined, none only none. */
static bool {p}_eq(struct {p}_v a, struct {p}_v b)
{{
    size_t i;
    if (a.k != b.k || a.n != b.n)
        return false;
    for (i = 0; i < a.n; i++)
        if (a.p[i] != b.p[i])
            return false;
    return true;
}}
""")
        if "true" in self.helpers:
            helpers.append(f"""
static bool {p}_true(struct {p}_v v)
{{
    return v.k == 2 && v.n != 0;
}}
""")
        if "field" in self.helpers:
            helpers.append(f"""
/* Field f of message m; of a message out of range (undefined in Jinja,
 * whose fields raise an error) the error flag, the render fails. */
static struct {p}_v {p}_field(const struct {p}_chat *st, struct {p}_out *o,
                              size_t m, int f)
{{
    struct {p}_v v = {{0, 0, 0}};
    if (m >= st->n) {{
        o->err = true;
        return v;
    }}
    v.p = st->text + st->msgs[m].off[f];
    v.n = st->msgs[m].len[f];
    v.k = st->msgs[m].kind[f];
    return v;
}}
""")
        if "nofield" in self.helpers:
            helpers.append(f"""
/* A field the C API does not set (undefined) of message m; of a message
 * out of range the error flag, as {p}_field. */
static struct {p}_v {p}_nofield(const struct {p}_chat *st, struct {p}_out *o, size_t m)
{{
    struct {p}_v v = {{0, 0, 0}};
    if (m >= st->n)
        o->err = true;
    return v;
}}
""")
        if "s" in self.helpers:
            helpers.append(f"""
/* v, a string operand of +: else Jinja's error (the error flag) and "". */
static struct {p}_v {p}_s(struct {p}_out *o, struct {p}_v v)
{{
    static const struct {p}_v empty = {{"", 0, 2}};
    if (v.k != 2) {{
        o->err = true;
        return empty;
    }}
    return v;
}}
""")
        if "cat" in self.helpers:
            helpers.append(f"""
/* Set the parts dst[0, n) of a variable: src[0, k) (k <= n), the rest
 * empty. */
static void {p}_cat(struct {p}_v *dst, size_t n, const struct {p}_v *src, size_t k)
{{
    static const struct {p}_v empty = {{0, 0, 0}};
    size_t i;
    for (i = 0; i < n; i++)
        dst[i] = i < k ? src[i] : empty;
}}
""")
        if "eq_cat" in self.helpers:
            helpers.append(f"""
/* Python's == of two strings of parts (a[0, na), b[0, nb)): the kinds of
 * their first parts unless both are strings, else their bytes.  Serial
 * (rule 9): two cursors walk both part lists at their own pace. */
static bool {p}_eq_cat(const struct {p}_v *a, size_t na, const struct {p}_v *b, size_t nb)
{{
    size_t i = 0, j = 0, x = 0, y = 0;
    if (a[0].k != 2 || b[0].k != 2)
        return a[0].k == b[0].k;
    for (;;) {{
        while (i < na && x == a[i].n) {{
            i++;
            x = 0;
        }}
        while (j < nb && y == b[j].n) {{
            j++;
            y = 0;
        }}
        if (i == na || j == nb)
            return i == na && j == nb;
        if (a[i].p[x] != b[j].p[y])
            return false;
        x++;
        y++;
    }}
}}
""")
        if "at" in self.helpers:
            helpers.append(f"""
/* messages[k] of the messages from start on: its index, st->n when out of
 * range (k < 0: from the end, as Python). */
static size_t {p}_at(const struct {p}_chat *st, size_t start, long k)
{{
    size_t len = st->n - start;
    if (k < 0)
        return (size_t)-(k + 1) < len ? st->n - (size_t)-(k + 1) - 1 : st->n;
    return (size_t)k < len ? start + (size_t)k : st->n;
}}
""")
        if "from" in self.helpers:
            helpers.append(f"""
/* messages[k:] of the messages from start on (k >= 0): its start. */
static size_t {p}_from(const struct {p}_chat *st, size_t start, long k)
{{
    return (size_t)k < st->n - start ? start + (size_t)k : st->n;
}}
""")
        lines = []
        for line in self.lines:
            pad, _, mark = line.partition(_SEG)
            if not mark:
                lines.append(line)
                continue
            cols = self.markers[int(mark)][2]
            if cols:
                lines += [pad + "for (j = 0; j < st->n; j++) {"] + [
                    f"{pad}    {p}_put_v(&o, st->msgs[j].r[{c}]);" for c in cols] + [pad + "}"]
        # The columns are cleared first: a loop that appends runs at most
        # once (at the top level), maybe not at all.
        clear = ["    for (j = 0; j < st->n; j++) {"] + [
            f"        st->msgs[j].r[{c}] = (struct {p}_v){{0, 0, 0}};"
            for c in range(self.slots)] + ["    }"] if self.slots else []
        body = "\n".join(decls + clear + ["    o.p = out;", "    o.cap = cap;", "    o.n = 0;",
                                          "    o.err = false;",
                                          "    (void)st;", "    (void)add_generation_prompt;"]
                         + [f"    (void)v{i};" for i in range(len(self.decls))]  # set, not read
                         + lines)
        fields = ", ".join(f"{i} {f}" for i, f in enumerate(FIELDS))
        # The strings a loop appends to (namespace), per message: written
        # by the render.
        slots = (f"\n    struct {p}_v r[{self.slots}]; /* {p}_chat_render's: the strings "
                 "a loop appends */" if self.slots else "")
        return f"""
/* The chat template.  The caller owns the state and its buffers: msgs, an
 * array of max_msgs messages, and text, cap bytes the strings are copied
 * to.  A message has the fields ({fields}), each with a kind
 * (0 undefined: left out, 2 string) and its bytes text[off, off + len). */
#define {P}_CHAT_ERROR ((size_t)-2)

struct {p}_v {{
    const char *p;
    size_t n;
    int k;
}};

struct {p}_chat_msg {{
    size_t off[{n}], len[{n}];
    unsigned char kind[{n}];{slots}
}};

struct {p}_chat {{
    struct {p}_chat_msg *msgs;
    size_t max_msgs, n;
    char *text;
    size_t cap, used;
}};

struct {p}_out {{
    char *p;
    size_t cap, n;
    bool err;
}};
{"".join(helpers)}
/* An empty conversation in the caller's buffers. */
void {p}_chat_init(struct {p}_chat *st, struct {p}_chat_msg *msgs, size_t max_msgs,
                   char *text, size_t cap)
{{
    st->msgs = msgs;
    st->max_msgs = max_msgs;
    st->n = 0;
    st->text = text;
    st->cap = cap;
    st->used = 0;
}}

static void {p}_chat_set(struct {p}_chat *st, struct {p}_chat_msg *m, int f,
                         const char *s, size_t len)
{{
    size_t i;
    m->off[f] = st->used;
    m->len[f] = s ? len : 0;
    m->kind[f] = s ? 2 : 0;
    for (i = 0; s && i < len; i++)
        st->text[st->used + i] = s[i];
    if (s)
        st->used += len;
}}

/* Append a message: role and content (UTF-8, role_len and content_len
 * bytes; NULL: the field is left out, undefined in the template, as
 * transformers drops the keys whose value is None).  Returns false, the
 * state unchanged, when msgs or text is full. */
bool {p}_chat_add(struct {p}_chat *st, const char *role, size_t role_len,
                  const char *content, size_t content_len)
{{
    struct {p}_chat_msg *m;
    size_t need = (role ? role_len : 0), more = (content ? content_len : 0);
    int f;
    if (st->n >= st->max_msgs || need > st->cap - st->used
        || more > st->cap - st->used - need)
        return false;
    m = &st->msgs[st->n];
    for (f = 0; f < {n}; f++) {{
        m->off[f] = m->len[f] = 0;
        m->kind[f] = 0;
    }}
    {p}_chat_set(st, m, {FIELDS.index("role")}, role, role_len);
    {p}_chat_set(st, m, {FIELDS.index("content")}, content, content_len);
    st->n++;
    return true;
}}

/* Render the conversation as transformers' apply_chat_template does.
 * Returns the length of the prompt written to out (not NUL-terminated),
 * (size_t)-1 when cap is too small, {P}_CHAT_ERROR where the template
 * raises an error (raise_exception, + of an undefined field, a field of a
 * message out of range). */
size_t {p}_chat_render(struct {p}_chat *st, bool add_generation_prompt,
                       char *out, size_t cap)
{{
    struct {p}_out o;
{body}
    if (o.err)
        return {P}_CHAT_ERROR;
    return o.n <= cap ? o.n : (size_t)-1;
}}
"""


def translate(prefix: str, template: str, config: dict | None) -> str:
    """C code rendering *template* (Jinja) as transformers does, the
    special tokens from *config* (``tokenizer_config.json``).  Raises
    :class:`TemplateUnsupported`."""
    return _Compiler(prefix, config).translate(template)

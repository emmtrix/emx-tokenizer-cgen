"""The IR of a chat template (:mod:`.ir`) translated to C: the body of
``<p>_chat_render`` (the rest of the API: :mod:`.runtime`).

Every expression gets a type at translation time:

* ``str``: a C ``struct <p>_v`` (bytes and a kind: undefined, none or
  string): message fields, string literals, the special tokens;
* ``cat``: a string of parts (``a + b``; a variable set to one: a C array
  of ``struct <p>_v``, its parts after the value empty), no dynamic memory:
  the parts point into the messages and literals; the kind is the first
  part's, the other parts are strings;
* ``bool``, ``int``: C ``bool`` / ``long`` expressions;
* ``iu``: an int or undefined (an item of a list out of range): a C
  ``long``, undefined the value _UNDEF_INT (no int's: see _LONG_MAX);
* ``msgs``: the messages from an index on; ``msg``: one message (its index);
  ``msgn``: one message or none (none the index _NONE_MSG);
* ``loop``: the ``loop`` of a ``for`` over the messages (or the tools);
* ``jv``: a value of the caller's tools (a C ``struct <p>_v``: a string,
  none, undefined, else kind 3, its JSON text; see :mod:`.jsonrt`), read
  where the template reads it, or a list or dict built at render time
  (kinds 4, 5: its items, views, in scratch, the arena); where the
  template takes a string, a string (``<p>_js``: else the error flag);
* ``acc``: a string growing in a namespace (its segments: see _segments);
  ``segs``: a value of ``a + b`` with such a string, its segments (C
  initializers of ``struct <p>_seg``) as of that point: compared, a truth
  value, tested.

What the translation does not know yet raises :class:`TemplateUnsupported`
naming it.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, fields
from decimal import Decimal
from typing import TypeGuard, cast

from jinja2.sandbox import modifies_known_mutable

from . import ir, jsonrt, runtime
from .analyze import (
    GENERATOR_TESTS,
    MOD_TESTS,
    RUNTIME_TESTS,
    Values,
    absent,
    attr_test,
    batch_args,
    first_last,
    float_default,
    generator,
    groupby_args,
    indent_args,
    json_options,
    json_separators,
    map_attribute,
    map_filter,
    markup_filter,
    minmax_options,
    mod_test,
    no_attribute,
    replace_args,
    reversible,
    reversible_str,
    runtime_test,
    select_attribute,
    sort_options,
    split_max,
    splitlines_keep,
    string_method,
    stringish,
    sum_options,
    test_values,
    unique_case,
    values_add,
    xmlattr_args,
)
from .domain import SCALARS, TOP
from .fold import _acts
from .ir import TemplateUnsupported
from .runtime import LITERAL_MAX, c_string

# The methods of a dict, a list, a string (Python 3.10 on: the same).
_METHODS = (
    frozenset({"clear", "copy", "fromkeys", "get", "items", "keys", "pop", "popitem",
               "setdefault", "update", "values"}),
    frozenset({"append", "clear", "copy", "count", "extend", "index", "insert", "pop",
               "remove", "reverse", "sort"}),
    frozenset({"capitalize", "casefold", "center", "count", "encode", "endswith",
               "expandtabs", "find", "format", "format_map", "index", "isalnum", "isalpha",
               "isascii", "isdecimal", "isdigit", "isidentifier", "islower", "isnumeric",
               "isprintable", "isspace", "istitle", "isupper", "join", "ljust", "lower",
               "lstrip", "maketrans", "partition", "removeprefix", "removesuffix", "replace",
               "rfind", "rindex", "rjust", "rpartition", "rsplit", "rstrip", "split",
               "splitlines", "startswith", "strip", "swapcase", "title", "translate", "upper",
               "zfill"}),
)
# The attributes of an int, a float, a bool (Python 3.10 to 3.13: is_integer
# of an int from 3.12).
# Kinds without items() (dictsort of them: Jinja's error)
# The filters of a split's pieces (kind strs) not of a list of them: their
# count, first, last.
_OF_PIECES = frozenset({"length", "count", "first", "last"})
# The filters of a tuple the same as of the list of its items.
_UNTUPLED = frozenset({"join", "list", "tojson", "sort", "unique", "map"})
_NOT_MAPPING = SCALARS | {"msgs", "strs", "slist", "list", "range"}
_NUMBER_ATTRS = frozenset({"as_integer_ratio", "bit_count", "bit_length", "conjugate",
                           "denominator", "from_bytes", "fromhex", "hex", "imag",
                           "is_integer", "numerator", "real", "to_bytes"})
# A generator's methods and other attributes (gi_frame, gi_code: the
# sandbox's undefined).
_GENERATOR_METHODS = frozenset({"close", "send", "throw"})
_GENERATOR_ATTRS = frozenset({"gi_running", "gi_suspended", "gi_yieldfrom"})


def _root(sym: ir.Sym) -> ir.Sym:
    """The symbol *sym* reads before a set: its outermost one, through a
    parameter bound to a name (a macro's: call by name) that name's."""
    seen = {sym}
    while True:
        nxt = sym.outer if sym.outer is not None \
            else sym.initial.sym if isinstance(sym.initial, ir.Name) else None
        if nxt is None or nxt in seen:
            return sym
        seen.add(nxt)
        sym = nxt


def _attrs_set(stmts: list[ir.Stmt], seen: set[ir.Macro] | None = None) -> set[ir.Sym | None]:
    """The namespaces (their root symbols, None: not known) an attribute of
    which *stmts* set: in them, in the macros they call."""
    seen = set() if seen is None else seen
    out: set[ir.Sym | None] = set()
    for s in ir.walk_deep(stmts):
        if isinstance(s, ir.SetAttr):
            out.add(None if s.sym is None else _root(s.sym))
        for x in ir.stmt_exprs(s):
            for a in ir.exprs(x):
                if isinstance(a, ir.FnCall) and a.macro not in seen:
                    seen.add(a.macro)
                    out |= _attrs_set(a.macro.body, seen)
    return out


def _attrs_read(e: ir.Expr, seen: set[ir.Sym] | None = None) -> set[ir.Sym]:
    """The namespaces (root symbols) of which *e* reads an attribute (an
    item, a method), also through a parameter (read where used)."""
    seen = set() if seen is None else seen
    out: set[ir.Sym] = set()
    for x in ir.exprs(e):
        if isinstance(x, (ir.Getattr, ir.Getitem, ir.Method)) and isinstance(x.obj, ir.Name):
            out.add(_root(x.obj.sym))
        if isinstance(x, ir.Name):
            sym = x.sym
            while sym.outer is not None:
                sym = sym.outer
            if sym.initial is not None and sym not in seen:
                seen.add(sym)
                out |= _attrs_read(sym.initial, seen)
    return out


def _arg_calls(e: ir.Expr):
    """The macro calls in *e* and in their arguments, not in their bodies
    (unlike ir.exprs)."""
    if isinstance(e, ir.MacroCall):
        yield e
        for a in e.args:
            yield from _arg_calls(a)
        return
    for f in fields(e):
        x = getattr(e, f.name)
        if isinstance(x, ir.Expr):
            yield from _arg_calls(x)
        elif isinstance(x, list):
            for a in x:
                yield from _arg_calls(a[1] if isinstance(a, tuple) else a)
        elif isinstance(x, dict):
            for a in x.values():
                yield from _arg_calls(a)


def _named(name: str) -> str:
    """A macro call's name in a refusal: the set block (lowered to a call
    of no arguments), a call block's body (its caller) as such."""
    return name if name.startswith("set block ") or name in ("call block", "with", "filter block") \
        else f"macro {name}"


def _method_codes(key: str) -> int:
    """P_jattr's codes of the attribute *key*: 2 bits each for a dict, a
    list, a string, a number or bool, a generator (from bit 0), 0 none, 1 a
    method, 2 a mutating one (the sandbox's undefined), 3 not translated: an
    attribute of a number (int's and float's differ by Python version), one
    of a newer Python than _METHODS', a generator's not a method.  Not of the
    generator's Python."""
    codes = 0
    for i, (methods, obj) in enumerate(zip(_METHODS, ({}, [], ""))):
        if key in methods:
            codes |= (2 if modifies_known_mutable(obj, key) else 1) << 2 * i
        elif hasattr(obj, key):
            codes |= 3 << 2 * i
    if key in _NUMBER_ATTRS or any(hasattr(x, key) for x in (0, 0.0, False)):
        codes |= 3 << 6
    if key in _GENERATOR_METHODS:
        codes |= 1 << 8
    elif key in _GENERATOR_ATTRS:
        codes |= 3 << 8
    return codes


def _jgetk_text() -> str:
    """The C of P_jgetk: v[k] of a value of the tools, k known at the
    render (the codes of P_jattr per attribute name, see _method_codes)."""
    names = sorted(n for n in set().union(*_METHODS, _NUMBER_ATTRS, _GENERATOR_METHODS,
                                               _GENERATOR_ATTRS) if _method_codes(n))
    rows = ",\n".join(f"    {{{c_string(n.encode())}, {len(n)}, {_method_codes(n)}u}}"
                      for n in names)
    return r"""
/* v[k] (Jinja's getitem), k a value known at the render: a string the
 * member of an object, a dict, else the attribute it names (P_jattr: of
 * the names below; of others none); an int (a bool 1 or 0) the item of an
 * array, a list, the code point of a string (P_jidx); another key (none,
 * a decimal, a list, ...) undefined.  Of undefined Jinja's error. */
static const struct { const char *s; size_t n; unsigned codes; } P_attrs[] = {
""" + rows + r"""
};

static struct P_v P_jgetk(struct P_out *o, struct P_v v, struct P_v k)
{
    struct P_v u = {0, 0, 0};
    size_t i, j;
    long x = 0;
    bool neg;
    if (k.k == 2) {
        for (i = 0; i < sizeof P_attrs / sizeof P_attrs[0]; i++) {
            if (P_attrs[i].n != k.n)
                continue;
            for (j = 0; j < k.n && P_attrs[i].s[j] == k.p[j]; j++)
                ;
            if (j == k.n)
                return P_jattr(o, v, k.p, k.n, true, P_attrs[i].codes);
        }
        return P_jget(o, v, k.p, k.n);
    }
    if (v.k == 0)
        o->err = true;
    if (k.k != 3 || k.n == 0)
        return u;
    if (k.p[0] == 't' || k.p[0] == 'f')
        return P_jidx(o, v, k.p[0] == 't');
    neg = k.p[0] == '-';
    for (i = neg; i < k.n; i++) {
        if (k.p[i] < '0' || k.p[i] > '9')
            return u;  /* (a decimal: Python's TypeError, undefined) */
        x = x < 100000000L ? x * 10 + (k.p[i] - '0') : 1000000000L;  /* (beyond any array) */
    }
    if (i == (size_t)neg)
        return u;
    return P_jidx(o, v, neg ? -x : x);
}
"""


jsonrt._helper("jgetk", ("jattr", "jget", "jidx"), _jgetk_text())

_SEG = "\0seg "  # a line: the read of a segment of a growing string (see _put_acc)
_COLS = "\0cols "  # in a line: the columns of a segment, up to a NUL (see _segments)
_WIDTH = "\0width "  # in a line: the parts per item of a segment, up to a NUL (see _items)

_JINJA_BINOPS = {"add": "Add", "sub": "Sub", "mul": "Mul", "div": "Div",
                 "floordiv": "FloorDiv", "mod": "Mod", "pow": "Pow"}
_JINJA_NAMES = (ir.Name, ir.Item, ir.LoopVar, ir.Undefined, ir.Messages,
                ir.AddGenerationPrompt, ir.RaiseException)


def _bound_name(s: ir.SetAttr) -> str:
    """The name of the namespace *s* sets an attribute of: of a macro's
    parameter (its initial the argument) the name it is bound to."""
    sym = s.sym
    while sym is not None and isinstance(sym.initial, ir.Name):
        sym = sym.initial.sym
    return s.name if sym is None else sym.name


def _undefined_or_int(t: _T) -> bool:
    """*t* is an int, an int or undefined, or undefined."""
    return t.kind in ("int", "iu") or t.kind == "str" and t.known == 0


def _listy(kinds: AbstractSet[str]) -> bool:
    """Of the kinds a value of ``+`` of lists may have (a list, of the tools
    an array), one a list."""
    return bool(kinds & {"slist", "list"}) and kinds <= {"slist", "list", "json"}


_NONE_MSG = "((size_t)-1)"  # a message or none (kind msgn): none (out of range, see _item)


def _kind(t: _T) -> str:
    """*t*'s kind in a message: a string known undefined or none named so."""
    if t.kind == "str" and t.known in (0, 1):
        return "undefined" if t.known == 0 else "none"
    return t.kind


def _jinja_type(e: ir.Expr) -> str:
    """The jinja2 node type *e* was lowered from (for messages)."""
    if isinstance(e, ir.BinOp):
        return _JINJA_BINOPS[e.op]
    if isinstance(e, _JINJA_NAMES):
        return "Name"
    if isinstance(e, ir.Namespace):
        return "Call"
    if isinstance(e, ir.Unsupported):
        return e.jinja
    return type(e).__name__


def _num_text(value: object) -> str | None:
    """An int, a bool, a finite float constant as the JSON text P_jeqc reads
    (a decimal, no exponent) of its value for Python's == of numbers: an
    int's, a bool's (true, false); a float's of an integer its exact int
    (2.0 ** 60, -0.0: 0); else its shortest decimal (repr's: a value of the
    tools, at most 15 significant digits, equal to the float only of that
    text).  Else None."""
    if type(value) in (int, bool):
        return json.dumps(value)
    if type(value) is not float or not math.isfinite(value):
        return None
    if value.is_integer():
        return str(int(value))
    return format(Decimal(repr(value)), "f")

def _float_text(value: float) -> str:
    """A float constant as an item of a value (kind 3): its JSON text
    (json.dumps: Python's repr, `2.0`, `1e-07`), read as a value of the
    tools is.  Compared by its decimal value: below 2^53 the repr's value
    orders as the float does against every int, every float of the tools
    and every other constant (the repr is the shortest decimal rounding to
    the float).  Not finite, or from 2^53 one not exactly its repr's value
    (`1e23`): a float known only at the render (TemplateUnsupported)."""
    if not math.isfinite(value) or abs(value) >= 2.0 ** 53 \
            and Decimal(repr(value)) != Decimal(value):
        raise TemplateUnsupported("float known only at the render")
    return json.dumps(value)

# The C operator of an ordering (of a sign: see P_jcmpi, P_jcmpc).
_ORDERS = {"lt": "<", "lteq": "<=", "gt": ">", "gteq": ">="}

# Kinds never equal to a float (Python's ==: a string, a dict, a list, none).
_FLOAT_NEVER = frozenset({"str", "msg", "msgs", "none", "undefined"})


@dataclass
class _Frame:
    insert: int  # index into the lines: where the scope's variables are initialized
    indent: int = 1
    branches: list[set[ir.Sym]] = field(default_factory=list)


@dataclass
class _T:
    """A typed expression: *kind* (see the module) and its C code."""

    kind: str
    c: str
    loop: dict | None = None  # kind "loop": the C names of its counters
    data: bytes | None = None  # a string known when translating: its bytes
    parts: list[_T] | None = None  # kind "cat": its parts (kind str)
    known: int | None = None  # kind "str": its kind when known (0 undefined, 1 none)
    string: bool = False  # kind "str": surely a string (its text known at the render only)
    sep: bytes | None = None  # kind "strs" (a split's pieces of string c): the separator
    msplit: int = -1  # kind "strs": its maxsplit (-1: every separator)
    rev: bool = False  # kind "strs": of rsplit (the separators found right to left)
    keep: bool | None = None  # kind "strs" of splitlines: its keepends (else None)
    part: int = 0  # kind "strs" of partition 1, of rpartition 2: its three pieces at sep
    segs: list[str] | None = None  # kind "segs": its segments (see _seg_list)
    opts: tuple[int, bool, str, bool] | None = None  # kind "json" of a jv: tojson's
    # indent, ensure_ascii, separators (C), sort_keys
    spec: str | None = None  # kind "sel" (of the messages from c on): its test (see _selection)
    listed: bool = False  # kind "sel": a list (indexed), not a generator
    end: str | None = None  # kind "msgs": the index past its last (None: st->n)
    to: tuple[str, str, str] | None = None  # kind "msgs" of a slice's end: P_to's
    # arguments but its start (of a variable of its start: its end, see _to)

    def pieces(self) -> list[_T]:
        """The parts of a "cat" (its parts known), else [self]."""
        if self.kind != "cat":
            return [self]
        assert self.parts is not None
        return self.parts


# The conversions of strftime_now (Python's, glibc's): the longest output.
STRFTIME = {"Y": 4, "y": 2, "m": 2, "d": 2, "e": 2, "j": 3, "b": 3, "B": 9, "a": 3, "A": 9,
            "%": 1}


def _strftime_max(fmt: str) -> int:
    """The longest output (bytes) of strftime of *fmt* (at least 1: an
    array's size); another conversion than STRFTIME's refused, and a NUL
    (Python's fails, the C format would end there)."""
    if "\0" in fmt:
        raise TemplateUnsupported("strftime_now of a format with NUL")
    n, i, data = 0, 0, fmt.encode("utf-8")
    while i < len(data):
        if data[i] != ord("%"):
            n, i = n + 1, i + 1
            continue
        conv = chr(data[i + 1]) if i + 1 < len(data) else ""
        if conv not in STRFTIME:
            raise TemplateUnsupported(f"strftime_now of format %{conv}")
        n, i = n + STRFTIME[conv], i + 2
    return max(n, 1)


def _bordered(sep: bytes) -> bool:
    """Whether a proper prefix of *sep* is its suffix (two of its matches
    may overlap: found right to left others than left to right)."""
    return any(sep[:i] == sep[-i:] for i in range(1, len(sep)))


def _reversed(e: ir.Expr) -> bool:
    """*e* is ``x[::-1]``."""
    if not (isinstance(e, ir.Getitem) and isinstance(e.key, ir.Slice)):
        return False
    step = e.key.step
    return (absent(e.key.start) and absent(e.key.stop)
            and (isinstance(step, ir.Const) and type(step.value) is int and step.value == -1
                 or isinstance(step, ir.Neg) and isinstance(step.operand, ir.Const)
                 and type(step.operand.value) is int and step.operand.value == 1))


def _operands(e: ir.Expr) -> list[ir.Expr]:
    """The operands of a chain of ``+``, left to right."""
    parts: list[ir.Expr] = []
    stack = [e]
    while stack:
        n = stack.pop()
        if isinstance(n, ir.BinOp) and n.op == "add":
            stack += [n.right, n.left]
        else:
            parts.append(n)
    return parts


def _simple(c: str) -> bool:
    """C expression *c* a variable or a constant (cheap to evaluate again)."""
    return re.fullmatch(r"[A-Za-z_]\w*|-?\d+L|\(-?\d+L\)", c) is not None


def _cond(c: str) -> str:
    """C expression *c* as an if's condition: without parentheses around
    all of it (``if ((a == b))``: clang's -Wparentheses-equality).  (The
    parentheses in a C string or character literal are not counted.)"""
    while c.startswith("(") and c.endswith(")") and _closing(c) == len(c) - 1:
        c = c[1:-1]
    return c


def _closing(c: str) -> int:
    """The index of the parenthesis closing the one *c* starts with (-1:
    none), the literals in *c* skipped (their escapes too)."""
    depth, quote, i = 0, "", 0
    while i < len(c):
        ch = c[i]
        if quote:
            if ch == "\\":
                i += 1  # (the escaped character)
            elif ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch in "()":
            depth += 1 if ch == "(" else -1
            if depth == 0:
                return i
        i += 1
    return -1


def _is_add(e: ir.Expr) -> TypeGuard[ir.BinOp]:
    return isinstance(e, ir.BinOp) and e.op == "add"


def _has_add(e: ir.Expr) -> bool:
    """*e* is ``a + b``, or a conditional with such a branch."""
    if isinstance(e, ir.CondExpr):
        return _has_add(e.then) or _has_add(e.else_)
    return _is_add(e)


# A long has 32 bits at least: every int is in [-_LONG_MAX, _LONG_MAX] (an
# operation beyond: the error flag, see _fits), so - and % of it are defined.
_LONG_MAX = 2**31 - 1
_UNDEF_INT = "(-2147483647L - 1)"  # kind iu: undefined (beyond every int)


_VAR = re.compile(r"v\d+")  # a C variable of the translation (its read: no effect)

# The kinds of operands of different kinds a conditional, ``and`` / ``or``
# translates as a value (see _as_jv).
_VALUE_KINDS = frozenset({"str", "cat", "int", "iu", "bool", "jv"})


class _Rope(Exception):
    """A variable set to a "cat" its translation took for a string (no
    ``+`` at the top of its value: a filter, a macro's output, ...): it is
    translated again with the variable a rope (see emit)."""

    def __init__(self, name: str):
        super().__init__(name)
        self.name = name


def _never(e: ir.Expr) -> bool:
    return False


def _statements_call(e: ir.Expr, done: AbstractSet[int] = frozenset(),
                     kept: Callable[[ir.Expr], bool] = _never) -> ir.MacroCall | None:
    """The call evaluated first in *e* (see ir.first_calls; but those of
    ids *done*, captured already) of a macro whose body is not one
    expression (see _as_parts, *kept*): captured before *e* (see
    _Compiler._hoist).  (A call before it of one expression: evaluated in
    place, an argument of the next one.)"""
    for call in ir.first_calls(e):
        if id(call) not in done and not _as_parts(call.body, kept=kept):
            return call
    return None


def _as_parts(stmts: list[ir.Stmt], top: bool = True,
              kept: Callable[[ir.Expr], bool] = _never) -> bool:
    """Whether a macro body *stmts* is one expression (see
    :meth:`_Compiler._body_parts`: texts, outputs, ifs, at its top sets
    but of values *kept* (a list: set once, a C variable; a set of the
    expression its value at each read))."""
    for s in stmts:
        if isinstance(s, ir.If):
            if not all(_as_parts(b, False, kept) for _, b in s.branches) \
                    or not _as_parts(s.orelse, False, kept):
                return False
            if any(_statements_call(t, kept=kept) is not None for t, _ in s.branches):
                return False  # (a test of a call of statements: see _Compiler._stmt_If)
        elif isinstance(s, ir.Set):
            if not top or isinstance(s.expr, ir.Namespace) or kept(s.expr):
                return False
            if _statements_call(s.expr, kept=kept) is not None:
                return False  # (a set block in it of statements: see _capture)
        elif isinstance(s, ir.SetAttr) and _statements_call(s.expr, kept=kept) is not None:
            return False
        elif isinstance(s, ir.Out) and _statements_call(s.expr, kept=kept) is not None:
            return False  # (an output of a call of statements: in place)
        elif not isinstance(s, (ir.Text, ir.Out, ir.UnsupportedStmt)):
            return False
    return True


class _Compiler:
    def __init__(self, prefix: str, values: Values,
                 ropes: AbstractSet[str], fields: tuple[str, ...]):
        self.p = prefix
        self.fields = fields  # the fields of a message the C API sets
        self.values = values  # of the analysis (.analyze)
        self.lines: list[str] = []
        self.helpers: set[str] = set()
        self.depth = 0  # nesting of for loops (names of their counters)
        self.loops = 0  # most for loops nested
        self.indent = 1
        # Per symbol set so far: its C variable; whether it is surely set
        # (bool, int and the messages have no undefined value).
        self.vars: dict[ir.Sym, _T] = {}
        self.sure: dict[ir.Sym, bool] = {}
        # Symbols whose outer value (of another kind) their C variable does
        # not start as: maybe not set where not sure (see _assign).
        self.lost: set[ir.Sym] = set()
        self.counters: dict[ir.For, dict] = {}  # per open for: its C counters
        # Per scope (the template, a for body): the line its variables are
        # initialized at and the symbols surely set in the open branches of
        # an if (a list per if level).
        self.frames: list[_Frame] = [_Frame(0)]
        self.decls: list[str] = []  # C declarations of the variables
        self.ropes: set[str] = set(ropes)  # the names set to a "cat" somewhere
        self.msgn_syms: set[ir.Sym] = set()  # those set to a message and to none (msgn)
        self.parts: dict[str, int] = {}  # per cat variable: most parts so far
        # Namespaces (set in one place, maybe in a for or if: there its
        # attributes set again each time): per name its attributes,
        # each a C variable (kind bool, int, str) or kind "acc", a string
        # that only grows (set ns.a = ns.a + ...), see _append.
        self.ns: dict[str, dict[str, _T]] = {}
        self.accs: set[tuple[str, str]] = set()  # (namespace, attribute) of kind acc
        self.resets: set[tuple[str, str]] = set()  # of them the ones set again (see _reset)
        self.ius: set[tuple[str, str]] = set()  # (namespace, attribute) set to undefined
        self.ns_syms: set[ir.Sym] = set()  # the symbols set to a namespace()
        self.ns_names: dict[str, str] = {}  # per namespace of a name taken before: the name
        self.mixed: frozenset[str] = frozenset()  # variables: see analyze.mixed_names
        self.jv_attrs: set[tuple[str, str]] = set()  # (namespace, attribute) of kind jv
        # The variables maybe undefined where an int (iu), with the ones
        # whose value they have before their set (see _iu_sym).
        self.iu_syms: set[ir.Sym] = set()
        self.ended: set[ir.Sym] = set()  # maybe set to messages with an end (see _ended)
        # Per acc: its value after its initial string, in program order:
        # ("local", C array, parts) of an append at the top level, ("slots",
        # loop, columns, rev) of the appends in a for over the messages (per
        # message i, msgs[i].r[column]; rev: a reversed for's, read from the
        # last message down), ("items", columns, array, count) of the appends
        # in a for over a value of the tools (per item its columns, in
        # scratch: see _items).
        self.segments: dict[tuple[str, str], list] = {}
        # of the for over a value of the tools translated (at the top level):
        # per growing string appended in it its segment
        self.item_segs: dict[tuple[str, str], tuple] | None = None
        self.slots = 0  # columns r[] of a message (K)
        self.loop_id = 0  # the for loop over the messages at the top level
        self.j = False  # the counter j is used
        self.markers: dict[int, tuple] = {}  # a read of a segment: see _put_acc
        self.dates: dict[str, str] = {}  # per strftime_now format: its C array
        self.tools = False  # the template reads the tools
        self.uses: set[str] = set()  # of "date", "generation_prompt": the render reads it
        self.jloops: set[int] = set()  # the depths of a for over the tools
        self.ocs = 0  # the captured outputs (set blocks: see _capture)
        # the calls captured before their expression (see _hoist): by id
        self.hoisted: dict[int, _T] = {}
        self.listed: set[int] = set()  # (a split's pieces a list: see translate)
        self.untupled: set[int] = set()  # (of partition too)
        self.bodies = 0  # the macro bodies (set blocks) translated in place open here
        # Their starts (each call's): a symbol of the body starting from
        # its outer symbol's value copies it there (see _init).
        self.body_frames: list[_Frame] = []
        # A growing string set again in a loop: the C variable of the row
        # of its last set (see _reset_in_for).
        self.reset_rows: dict[tuple[int, tuple[str, str]], str] = {}
        self.ploops: set[int] = set()  # of a for with a test (p: the items passed)
        self.mloops: set[int] = set()  # of those counting their items ahead (m)
        self.qloops: set[int] = set()  # of those reading loop.previtem (q, r)
        self.uloops: set[int] = set()  # for over the tools reading loop.previtem (u)
        self.wloops: set[int] = set()  # for over the tools reading loop.nextitem (w)
        self.eloops: set[int] = set()  # of those over messages with an end (e)
        self.rloops: set[int] = set()  # the depths of a for over a range (b: its start)
        self.no_tools: str | None = None  # why the tools were not translated
        self.refused: tuple[str, ...] = ()  # the JSON fields not translated
        self.why: str | None = None  # why (those or the tools)
        # The macro function translated (None: the render), the C functions
        # of all (shared: per macro its C name and text, "" while translated).
        self.fn: ir.Macro | None = None
        self.functions: dict[ir.Macro, tuple[str, str]] = {}
        self.fn_names: list[str] = []  # of the functions, all translated so far

    # --- symbols -------------------------------------------------------

    def _value(self, sym: ir.Sym) -> _T:
        """*sym*'s value: its C variable once set, else the value it starts
        with (its outer symbol's, its initial)."""
        var = self.vars.get(sym)
        if var is not None:
            if not self.sure.get(sym, True) \
                    and not any(sym in b for f in self.frames for b in f.branches):
                # (set in an open branch: on the way here)
                if var.kind not in ("str", "cat", "jv", "iu") or sym in self.lost:
                    raise TemplateUnsupported(f"variable {sym.name} maybe not set")
                start = self._start(sym)
                if start is not None and not isinstance(start, ir.Undefined):
                    # (its zero undefined: not the start, not translated)
                    self.jexpr(start)  # (raises: why)
            return var
        if sym.outer is not None:
            return self._value(sym.outer)
        assert sym.initial is not None  # (set by the lowering)
        t = self.jexpr(sym.initial)  # (translated at each read)
        if t.kind == "sel" and not t.listed:  # (Jinja's generator: its first use consumes it)
            raise TemplateUnsupported(f"parameter {sym.name} of a selection not a list")
        return t

    def _start(self, sym: ir.Sym) -> ir.Expr | None:
        """The initial *sym* starts with where it is not set (of the outermost
        symbol of it not set), None where that one is set (a C variable)."""
        s = sym
        while s.outer is not None:
            s = s.outer
            if s in self.vars:
                return None
        return s.initial

    def _outer(self, sym: ir.Sym) -> _T | None:
        """The value *sym* starts with, if surely set (not undefined)."""
        s = sym
        while s.outer is not None:
            s = s.outer
            if s in self.vars:
                break
        if s not in self.vars and isinstance(s.initial, (ir.Undefined, ir.Unsupported)):
            return None
        try:
            if s is sym:
                assert s.initial is not None
                return self.jexpr(s.initial)
            return self._read(s)
        except TemplateUnsupported:
            return None

    def _read(self, sym: ir.Sym) -> _T:
        t = self._value(sym)
        if t.kind == "cat" and t.parts is None:  # a variable: its parts so far
            return _T("cat", t.c, parts=[_T("str", f"{t.c}[{i}]")
                                         for i in range(self.parts[t.c])])
        return t

    # --- expressions ---------------------------------------------------

    def _undefined(self) -> _T:
        return _T("str", f"(struct {self.p}_v){{0, 0, 0}}", known=0)

    def _none(self) -> _T:
        return _T("str", f"(struct {self.p}_v){{0, 0, 1}}", known=1)

    def _msgn(self, t: _T) -> str | None:
        """*t* as the index of a message or none (kind msgn): of a message
        its index, of none _NONE_MSG, of undefined st->n (evaluated: it
        may set the error flag); else None."""
        if t.kind in ("msg", "msgn"):
            return t.c
        if t.kind == "str" and t.known in (0, 1):
            c = _NONE_MSG if t.known == 1 else "st->n"
            return c if t.c in (self._none().c, self._undefined().c) else f"((void)({t.c}), {c})"
        return None

    def _literal(self, value: str) -> _T:
        data = value.encode("utf-8")
        if len(data) > LITERAL_MAX:
            raise TemplateUnsupported("string literal longer than 4000 bytes in an expression")
        return _T("str", f"(struct {self.p}_v){{{c_string(data)}, {len(data)}, 2}}",
                  data=data)

    def expr(self, e: ir.Expr) -> _T:
        """*e* translated; a value of the tools where a string is taken
        (see the module)."""
        t = self.jexpr(e)
        if t.kind == "jv":
            self.helpers.add("js")
            return _T("str", f"{self.p}_js(&o, {t.c})")
        return t

    def jexpr(self, e: ir.Expr) -> _T:
        """*e* translated, a value of the tools kept (kind jv)."""
        method = getattr(self, f"_expr_{type(e).__name__}", None)
        if method is None:
            raise TemplateUnsupported(f"expression {_jinja_type(e)}")
        t = method(e)
        if t.kind == "msgn" and "none" not in self.values.get(e, TOP).kinds:
            return _T("msg", t.c)  # (narrowed: x and x.a, x is not none and ...)
        if t.kind == "strs" and id(e) in self.listed:  # (see translate)
            return _T("jv", self._plist(t, id(e) in self.untupled))
        return t

    def _expr_Unsupported(self, e: ir.Unsupported) -> _T:
        raise TemplateUnsupported(e.reason)

    def _expr_Undefined(self, e: ir.Undefined) -> _T:
        return self._undefined()

    def _expr_Messages(self, e: ir.Messages) -> _T:
        return _T("msgs", "0")

    def _expr_AddGenerationPrompt(self, e: ir.AddGenerationPrompt) -> _T:
        self.uses.add("generation_prompt")
        return _T("bool", "add_generation_prompt")

    def _expr_RaiseException(self, e: ir.RaiseException) -> _T:
        return _T("raise", "")

    def _expr_Tools(self, e: ir.Tools) -> _T:
        self.tools = True
        return _T("jv", "tv")

    def _expr_Function(self, e: ir.Function) -> _T:
        raise TemplateUnsupported(f"function {e.name} as a value")

    def _expr_Strftime(self, e: ir.Strftime) -> _T:
        """``strftime_now(fmt)``: the caller's date formatted into an array
        of the render (one per format), as long as the longest output of
        *fmt*; no date (NULL) or an invalid one: Jinja's error (the error
        flag)."""
        c = self.dates.get(e.fmt)
        if c is None:
            c = f"v{len(self.decls)}"
            self.decls.append(f"char {c}[{_strftime_max(e.fmt)}];")
            self.dates[e.fmt] = c
        self.helpers.add("date")
        self.uses.add("date")
        return _T("str", f"{self.p}_date(&o, date, {c_string(e.fmt.encode())}, {c})")

    def _expr_Item(self, e: ir.Item) -> _T:
        loop = self.counters[e.loop]
        if "member" in loop:  # a (key, value) pair: its elements only (see _expr_Getitem)
            raise TemplateUnsupported("the pair of a for over items() as a value")
        if "item" in loop:  # of the tools
            return _T("jv", loop["item"])
        if "char" in loop:  # of a string
            return _T("str", loop["char"])
        if "int" in loop:  # of a range
            return _T("int", loop["int"])
        return _T("msg", loop["i"])

    def _expr_LoopVar(self, e: ir.LoopVar) -> _T:
        return _T("loop", "", self.counters[e.loop])

    def _expr_Name(self, e: ir.Name) -> _T:
        return self._read(e.sym)

    def _expr_Const(self, e: ir.Const) -> _T:
        v = e.value
        if isinstance(v, bool):
            return _T("bool", "true" if v else "false")
        if isinstance(v, int):
            if not -(2**31) < v < 2**31:  # long has 32 bits at least
                raise TemplateUnsupported(f"integer {v} outside of 32 bits")
            return _T("int", f"{v}L")
        if isinstance(v, str):
            return self._literal(v)
        if isinstance(v, float):  # (a known one folded: see fold)
            raise TemplateUnsupported("float known only at the render")
        return self._none()  # none: only from the template (transformers drops None fields)

    def _expr_BinOp(self, e: ir.BinOp) -> _T:
        if e.op == "add":
            return self._add(e)
        if e.op == "sub":
            return self._sub(e)
        if e.op == "mod":
            return self._mod(e)
        if e.op == "floordiv":
            return self._floordiv(e)
        if e.op == "pow":
            return self._pow(e)
        if e.op == "mul":
            return self._mul(e)
        raise TemplateUnsupported(f"expression {_jinja_type(e)}")

    @staticmethod
    def _fits(*intervals: tuple[float, float]) -> bool:
        """Whether the values of an int computation (*intervals*: of each
        step, from the analysis) surely fit [-_LONG_MAX, _LONG_MAX]; else
        the computation is checked at run time (beyond: the error flag,
        where Python's ints are unbounded)."""
        return all(-_LONG_MAX <= lo <= hi <= _LONG_MAX for lo, hi in intervals)

    def _checked(self, op: str, a: str, b: str) -> str:
        """``a op b`` (op "add", "sub" or "mul") of ints checked at run time."""
        self.helpers.add(op)
        return f"{self.p}_{op}(&o, {a}, {b})"

    def _bounds(self, e: ir.Expr) -> tuple[float, float]:
        v = self.values.get(e)
        if v is not None and v.kinds == {"bool"}:  # (as an int: 1 / 0)
            return (0, 1)
        if v is not None and "json" in v.kinds:  # (where an int: see P_jint)
            return (-2147483647, 2147483647)
        return (v.lo, v.hi) if v is not None else (-math.inf, math.inf)

    def _int(self, t: _T, e: ir.Expr) -> _T:
        """*t* (the translation of *e*) where Jinja takes an int
        (arithmetic, an ordering): of kind iu undefined is Jinja's error
        (the error flag), its value then one in *e*'s interval (the bounds
        of the computation, see _fits, hold)."""
        if t.kind == "bool":  # Python's int 1 / 0
            return _T("int", f"(long)({t.c})")
        if t.kind != "iu":
            return t
        lo, hi = self._bounds(e)
        self.helpers.add("iu")
        return _T("int", f"{self.p}_iu(&o, {t.c}, {int(min(max(0, lo), hi))}L)")

    def _sub(self, e: ir.BinOp) -> _T:
        """``a - b`` of ints (an int and a value of the tools: see P_jint)."""
        a, b = (self._int(self._jint(self.jexpr(x)), x) for x in (e.left, e.right))
        if a.kind != "int" or b.kind != "int":
            raise TemplateUnsupported(f"- of {a.kind} and {b.kind}")
        if self._fits(self._bounds(e)):
            return _T("int", f"({a.c} - {b.c})")
        return _T("int", self._checked("sub", a.c, b.c))

    def _mul(self, e: ir.BinOp) -> _T:
        """``a * b`` of ints (an int and a value of the tools: see P_jint),
        checked at run time where it may not fit (see _fits).  A value
        maybe a string (a string variable set again to a bool or an int)
        is not translated: Python repeats the string.  Of a string and an
        int: see _repeat."""
        if self.values.get(e, TOP).kinds == {"str"}:
            return self._repeat(e)
        if self.values.get(e, TOP).kinds == {"list"}:  # (of a list and an int: analyze)
            return self._list_repeat(e)
        ts = []
        for x, y in ((e.left, e.right), (e.right, e.left)):
            if self.values.get(x, TOP).kinds & {"slist", "list", "msgs", "sel", "strs"} \
                    and self.values.get(y, TOP).kinds & {"int", "bool", "json"}:
                # (maybe a list, not surely one, the other maybe a count:
                # Python's repetition of it at the render)
                raise TemplateUnsupported("* of a value maybe a list")
        for x in (e.left, e.right):
            t = self.jexpr(x)
            if t.kind == "jv" and "str" in self.values.get(x, TOP).kinds:
                raise TemplateUnsupported("* of a value maybe a string")
            ts.append(self._int(self._jint(t), x))
        a, b = ts
        if a.kind != "int" or b.kind != "int":
            raise TemplateUnsupported(f"* of {a.kind} and {b.kind}")
        if self._fits(self._bounds(e)):
            return _T("int", f"({a.c} * {b.c})")
        return _T("int", self._checked("mul", a.c, b.c))

    def _list_repeat(self, e: ir.BinOp) -> _T:
        """``l * n``, ``n * l`` of a list (the messages: their dicts) and an
        int (a bool: 1 / 0): Python's repetition of its items in scratch
        (see P_lrep)."""
        left = self.values.get(e.left, TOP).kinds <= {"slist", "list", "msgs"}
        lx, nx = (e.left, e.right) if left else (e.right, e.left)
        lt = self._as_value(self.jexpr(lx))
        n = self._int(self._jint(self.jexpr(nx)), nx)
        if lt.kind != "jv" or n.kind != "int":
            raise TemplateUnsupported(f"* of {_kind(lt)} and {_kind(n)}")
        self.helpers.add("lrep")
        return _T("jv", f"{self.p}_lrep(&o, {lt.c}, {n.c})")

    def _repeat(self, e: ir.BinOp) -> _T:
        """``s * n``, ``n * s`` of a string and an int (a bool: 1 / 0; see
        analyze): Python's repetition in scratch (see P_srep), the string
        checked to be one (else Jinja's error: the error flag)."""
        x, y = (e.right, e.left) if self._is_number(e.left) else (e.left, e.right)
        parts = self._string_parts([self._narrow(self._operand(x))])
        s = parts[0] if len(parts) == 1 and parts[0].kind == "str" \
            else _T("str", self._joined(_T("cat", "", parts=parts)))
        n = self._int(self.expr(y), y)
        if n.kind != "int":
            raise TemplateUnsupported(f"* of str and {n.kind}")
        self.helpers.add("srep")
        return _T("str", f"{self.p}_srep(&o, {s.c}, {n.c})", string=True)

    def _is_number(self, e: ir.Expr) -> bool:
        """Whether *e* is an int or a bool, maybe undefined (by the
        analysis: undefined Jinja's error; a constant)."""
        if isinstance(e, ir.Const):
            return isinstance(e.value, int)
        kinds = self.values.get(e, TOP).kinds - {"undefined"}
        return bool(kinds) and kinds <= {"int", "bool"}

    def _expr_Neg(self, e: ir.Neg) -> _T:
        """``-a`` of an int (a value of the tools: see P_jint): it fits (an
        int's value is within [-_LONG_MAX, _LONG_MAX], see _fits)."""
        a = self._int(self._jint(self.jexpr(e.operand)), e.operand)
        if a.kind != "int":
            raise TemplateUnsupported(f"- of {a.kind}")
        return _T("int", f"(-{a.c})")

    def _mod(self, e: ir.BinOp) -> _T:
        """``a % b`` of ints (an int and a value of the tools: see P_jint):
        Python's (the sign of b); of b 0 Jinja's error (the error flag)."""
        a, b = (self._int(self._jint(self.jexpr(x)), x) for x in (e.left, e.right))
        if a.kind != "int" or b.kind != "int":
            raise TemplateUnsupported(f"% of {a.kind} and {b.kind}")
        self.helpers.add("mod")
        return _T("int", f"{self.p}_mod(&o, {a.c}, {b.c})")

    def _mod_eq(self, e: ir.BinOp, r: int, op: str) -> _T:
        """Python's ``x % n == r`` (*op* "ne": ``!=``; also of Jinja's odd,
        even, divisibleby) of x maybe a value of the tools, n an int (a
        value of the tools: see P_jint), r an int: of a value of the tools
        a string its % format (a string, never equal; or its error), see
        P_jmodeq; else as of ``%`` (see _mod)."""
        x = self.jexpr(e.left)
        n = self._int(self._jint(self.jexpr(e.right)), e.right)
        if x.kind == "jv" and n.kind == "int":
            self.helpers.add("jmodeq")
            c = f"{self.p}_jmodeq(&o, {x.c}, {n.c}, {r}L)"
            return _T("bool", c if op == "eq" else f"!{c}")
        a = self._int(self._jint(x), e.left)
        if a.kind != "int" or n.kind != "int":
            raise TemplateUnsupported(f"% of {a.kind} and {n.kind}")
        self.helpers.add("mod")
        return _T("bool", f"({self.p}_mod(&o, {a.c}, {n.c}) {'==' if op == 'eq' else '!='} "
                          f"{r}L)")

    def _floordiv(self, e: ir.BinOp) -> _T:
        """``a // b`` of ints (an int and a value of the tools: see P_jint):
        Python's (toward minus infinity; it fits: an
        int's value is within [-_LONG_MAX, _LONG_MAX]); of b 0 Jinja's error
        (the error flag)."""
        a, b = (self._int(self._jint(self.jexpr(x)), x) for x in (e.left, e.right))
        if a.kind != "int" or b.kind != "int":
            raise TemplateUnsupported(f"// of {a.kind} and {b.kind}")
        self.helpers.add("fdiv")
        return _T("int", f"{self.p}_fdiv(&o, {a.c}, {b.c})")

    def _pow(self, e: ir.BinOp) -> _T:
        """``a ** b`` of ints (an int and a value of the tools: see P_jint)
        of an exponent surely >= 0: Python's int, beyond 32 bits the error
        flag.  An exponent maybe negative (Python's float) not translated."""
        a, b = (self._int(self._jint(self.jexpr(x)), x) for x in (e.left, e.right))
        if a.kind != "int" or b.kind != "int":
            raise TemplateUnsupported(f"** of {a.kind} and {b.kind}")
        if self._bounds(e.right)[0] < 0:
            raise TemplateUnsupported("** of an exponent maybe negative (Python's float)")
        self.helpers.add("pow")
        return _T("int", f"{self.p}_pow(&o, {a.c}, {b.c})")

    def _add(self, e: ir.BinOp) -> _T:
        """``a + b``: of ints their sum; of strings a "cat" of their parts,
        each checked to be a string (else Jinja's error: the error flag); of
        lists a value (P_lcat), of operands maybe lists, none surely a
        string, a value by Python's + at the render (P_jadd)."""
        operands = _operands(e)
        values = [self._sum_value(x) for x in operands] if self._values_sum(e) else []
        if values and all(t.kind == "jv" for t in values):
            # Values of the tools only: Python's + by their kinds at the
            # render (see P_jadd).
            self.helpers.add("jadd")
            c = values[0].c
            for t in values[1:]:
                c = f"{self.p}_jadd(&o, {c}, {t.c})"
            return _T("jv", c)
        ks = [self.values.get(x, TOP).kinds for x in operands]
        sure = any(k and k <= {"slist", "list", "msgs"} for k in ks)
        if any(k & {"slist", "list"} for k in ks) and (
                sure or all(k != {"str"} for k in ks)):
            # Lists (Python's +; of a value of the tools: an array, else
            # Python's error, the error flag): one surely a list, the others'
            # too (P_lcat); else, no operand surely a string, by their kinds
            # at the render (P_jadd: also strings, numbers).  (One surely a
            # string, none surely a list: the strings' below, each checked.)
            typed = [self._as_value(self.jexpr(x)) for x in operands]
            if any(t.kind not in ("jv", "str") for t in typed):
                raise TemplateUnsupported("+ of a list and " + next(
                    _kind(t) for t in typed if t.kind not in ("jv", "str")))
            call = "lcat" if sure else "jadd"
            self.helpers.add(call)
            c = typed[0].c
            for t in typed[1:]:
                c = f"{self.p}_{call}(&o, {c}, {t.c})"
            return _T("jv", c)
        self._str_or_number_add(e)
        if self.values.get(e, TOP).kinds == {"int"} and any("json" in k for k in ks):
            # Ints and values of the tools (maybe none, undefined: a get, a
            # conditional; see analyze): Python's + of ints, as one value
            # each (see P_jint; none, undefined, a string: the render fails).
            typed = [self._jint(self._value_operand(x)) if "json" in k else self.jexpr(x)
                     for x, k in zip(operands, ks)]
        else:
            typed = [self._operand(x) for x in operands]
        kinds = {t.kind for t in typed}
        if "jv" in kinds and kinds & {"int", "iu", "bool"} and kinds <= {"jv", "int", "iu", "bool"}:
            typed = [self._jint(t) for t in typed]  # Python's + of ints
        typed = [self._narrow(t) for t in typed]  # (else: where a string is taken)
        if all(t.kind in ("int", "iu", "bool") for t in typed):  # (a bool: 1 / 0)
            typed = [self._int(t, x) for t, x in zip(typed, operands)]
            # C adds left to right: each partial sum must fit.
            lo = hi = 0
            sums = []
            for x in operands:
                xlo, xhi = self._bounds(x)
                lo, hi = lo + xlo, hi + xhi
                sums.append((lo, hi))
            if self._fits(*sums):
                return _T("int", "(" + " + ".join(t.c for t in typed) + ")")
            c = typed[0].c  # checked only the partial sums that may not fit
            for t, s in zip(typed[1:], sums[1:]):
                c = f"({c} + {t.c})" if self._fits(s) else self._checked("add", c, t.c)
            return _T("int", c)
        if any(t.kind in ("acc", "segs") for t in typed):
            # With a growing string: its segments as of here (a snapshot:
            # the string may grow later), the other operands' parts.
            segs: list[str] = []
            for t in typed:
                segs += self._seg_list(t) if t.kind in ("acc", "segs") \
                    else self._seg_list(_T("cat", "", parts=self._string_parts([t])))
            return _T("segs", "", segs=segs)
        return _T("cat", "", parts=self._string_parts(typed))

    def _str_or_number_add(self, e: ir.BinOp) -> None:
        """Refuses ``a + b`` of a value maybe a string, maybe a number (a
        string variable set again to a bool or an int) and no operand surely
        a string: Python's + of strings or of ints.  (With one surely a
        string: the strings', each checked.)"""
        ks = [self.values.get(x, TOP).kinds for x in _operands(e)]
        if any("str" in k and k & {"int", "bool"} and "json" not in k for k in ks) \
                and all(k != {"str"} for k in ks):
            raise TemplateUnsupported("+ of a value maybe a string or a number")

    def _values_sum(self, e: ir.BinOp) -> bool:
        """Whether *e* (a ``+``) is of values of the tools (maybe undefined,
        a sum of them; others maybe ints, bools, none: see analyze), not
        of ints: Python's ``+`` by their kinds at the render."""
        ks = [self.values.get(x, TOP).kinds for x in _operands(e)]
        return self.values.get(e, TOP).kinds != {"int"} and values_add(ks)

    def _sum_value(self, x: ir.Expr) -> _T:
        """An operand of a sum of values (see _values_sum) as a value: an
        int, a bool, none its JSON text (see _as_jv)."""
        t = self.jexpr(x)
        if t.kind == "jv":
            return t
        return _T("jv", self._as_jv(self._as_value(t), "an operand of +"))

    def _value_operand(self, e: ir.Expr) -> _T:
        """*e* (a value of the tools, maybe none or undefined) as one value
        (an int, a bool kept: Python's int of it)."""
        t = self.jexpr(e)
        if t.kind not in ("jv", "int", "iu", "bool"):
            raise TemplateUnsupported(f"+ of {_kind(t)} as a value")
        return t

    def _jint(self, t: _T) -> _T:
        """*t* where Python adds an int: a value of the tools its int (see
        P_jint), else itself."""
        if t.kind != "jv":
            return t
        self.helpers.add("jint")
        return _T("int", f"{self.p}_jint(&o, {t.c})")

    def _operand(self, e: ir.Expr) -> _T:
        """An operand of ``+`` (a value of the tools kept): a conditional
        split (see _split) its segments, a branch not a string Jinja's
        error."""
        cond = self._split(e)
        return self.jexpr(e) if cond is None else self._cond_segs(cond, checked=True)

    def _copied(self, t: _T) -> _T:
        """*t*, a growing string (or a + of one) its string as of here: a
        copy in scratch (it may be set again or grow later)."""
        if t.kind not in ("acc", "segs"):
            return t
        self.helpers.add("segs_str")
        return _T("str", f"{self.p}_segs_str(&o, st, {self._segments(t)})", string=True)

    def _one(self, t: _T) -> _T:
        """*t* where one string is taken: a + of strings joined (in
        scratch), a growing string its string as of here (see _copied)."""
        if t.kind == "cat":
            return _T("str", self._joined(t))
        return self._copied(t)

    def _string_parts(self, typed: list[_T]) -> list[_T]:
        """The parts of the operands of a ``+`` of strings, the first part
        of each checked to be a string."""
        parts = []
        for t in typed:
            t = self._copied(t)
            if t.kind not in ("str", "cat"):
                raise TemplateUnsupported(f"+ of {t.kind}")
            first, *rest = t.pieces()
            if first.data is None and not first.string:
                self.helpers.add("s")
                first = _T("str", f"{self.p}_s(&o, {first.c})")
            parts += [first, *rest]
        return parts

    def _str_of(self, t: _T, what: str, e: ir.Expr | None = None) -> _T:
        """Jinja's ``str`` of *t* (the translation of *e*): a string itself,
        none "None", undefined "", a bool "True" / "False", an int its
        decimal (see _decimal)."""
        if t.kind == "acc" or t.data is not None or t.kind == "str" and t.string:
            # (an acc starts with a string)
            return t
        if t.kind in ("int", "iu") and e is not None and re.search(r"\w\(", t.c):
            # A call in it (a count, a checked operation, ...): evaluated
            # once, its decimal in scratch (else per digit, no scratch).
            self.helpers.add("ldec")
            return _T("str", f"{self.p}_ldec(&o, {t.c})", string=True)
        if t.kind in ("int", "iu") and e is not None:
            return self._decimal(t, self._bounds(e))
        if t.kind == "cat":  # a string where its first part is (that may be not)
            first, *rest = t.pieces()
            if first.data is None and not first.string:
                self.helpers.add("string")
                first = _T("str", f"{self.p}_string({first.c})")
            return _T("cat", "", parts=[first, *rest])
        if t.kind == "bool":
            yes, no = self._literal("True"), self._literal("False")
            return _T("str", f"(({t.c}) ? {yes.c} : {no.c})")
        if t.kind != "str":
            raise TemplateUnsupported(f"{what} of {t.kind}")
        if t.known is not None:
            return self._literal("None" if t.known == 1 else "")
        self.helpers.add("string")
        return _T("str", f"{self.p}_string({t.c})")

    def _decimal(self, t: _T, bounds: tuple[float, float]) -> _T:
        """The decimal of int *t* (in *bounds*): a "cat" of a part per
        digit its bounds allow (and the sign if negative ones), each a
        view of a constant (no buffer: the string may be kept, copied,
        accumulated); the digits before its first empty.  *t* is evaluated
        per part (an int's translation is pure but for the error flag, set
        alike each time: in a value a temporary is no option, the parts of
        an initializer are evaluated in no set order; an output passes one,
        see _stmt_Out)."""
        lo, hi = bounds
        width = len(str(int(min(max(-lo, hi, 0), _LONG_MAX))))
        self.helpers.add("digit")
        digit = "digit"
        if t.kind == "iu":  # undefined: "" (every part empty)
            self.helpers.add(digit := "idigit")
        parts = [_T("str", f"{self.p}_{digit}({t.c}, 0UL)")] if lo < 0 else []
        parts += [_T("str", f"{self.p}_{digit}({t.c}, {10 ** j}UL)")
                  for j in reversed(range(width))]
        return parts[0] if len(parts) == 1 else _T("cat", "", parts=parts)

    def _expr_List(self, e: ir.List) -> _T:
        """A list literal: its items (values: see _item_value) copied to
        scratch (kind 4)."""
        return self._container([self._item_value(x, "list") for x in e.items], 4)

    def _fail(self) -> str:
        """The statement of Jinja's error: the render returns it (a macro
        function sets the error flag and returns)."""
        if self.fn is None:
            return f"return {self.p.upper()}_CHAT_ERROR;"
        return "return (po->err = true);"

    def _expr_Param(self, e: ir.Param) -> _T:
        return _T("jv", f"a[{e.index}]")

    def _expr_FnCall(self, e: ir.FnCall) -> _T:
        """The output of a macro function as a string in scratch (see
        P_fstr: rendered twice, so the call counts 8 calls deep, nested
        calls as values at most 2**8 times Jinja's time)."""
        self.helpers.add("fstr")
        name, args, depth = self._fn_call(e)
        depth = "d + 8" if self.fn is not None else "0"
        return _T("str", f"{self.p}_fstr(&o, st, {name}, {args}, {depth})")

    def _fn_call(self, e: ir.FnCall) -> tuple[str, str, str]:
        """The C function of the call *e* (translated at its first call), its
        arguments (values, see _item_value) and depth (64 calls deep: the
        error flag, where Python's recursion limit stops Jinja)."""
        p = self.p
        fn = e.macro
        if fn not in self.functions:
            name = f"{p}_m{len(self.fn_names)}"  # (names never reused)
            if re.fullmatch(r"[A-Za-z0-9_]+", fn.name):
                name += f"_{fn.name}"
            self.fn_names.append(name)
            before = dict(self.functions)
            self.functions[fn] = (name, "")
            sub = _Compiler(p, self.values, self.ropes, self.fields)
            sub.fn, sub.functions, sub.mixed = fn, self.functions, self.mixed
            sub.fn_names = self.fn_names
            try:
                text = sub.translate(fn.body)
            except TemplateUnsupported:  # (where caught: those translated since dropped,
                self.functions.clear()  # never called untranslated)
                self.functions.update(before)
                raise
            self.helpers |= sub.helpers
            self.functions[fn] = (name, text)
        args = [self._item_value(a, f"argument of macro {fn.name}") for a in e.args]
        a = f"(const struct {p}_v[]){{{', '.join(args)}}}" if args \
            else f"(const struct {p}_v *)0"
        return self.functions[fn][0], a, "d + 1" if self.fn is not None else "0"

    def _expr_Dict(self, e: ir.Dict) -> _T:
        """A dict literal: its keys and values (see _item_value) copied to
        scratch (kind 5)."""
        items: list[str] = []
        for key, x in e.items:
            items += [self._literal(key).c, self._item_value(x, "dict")]
        return self._container(items, 5)

    def _expr_DictOf(self, e: ir.DictOf) -> _T:
        """``dict(base, k=a, ...)``: base's members updated by the keyword
        arguments (see _item_value), in scratch (P_jdict)."""
        p = self.p
        base = self._item_value(e.base, "dict")
        items: list[str] = []
        for key, x in e.items:
            items += [self._literal(key).c, self._item_value(x, "dict")]
        kv = f"({p}_lit(&o), (const struct {p}_v[]){{{', '.join(items)}}})" if items \
            else f"(const struct {p}_v *)0"
        self.helpers |= {"jdict", "lit"} if items else {"jdict"}
        return _T("jv", f"{p}_jdict(&o, {base}, {kv}, {len(e.items)})")

    def _as_value(self, t: _T) -> _T:
        """*t* a message (the messages) as a value: a dict of its fields
        set (a list of theirs: see P_msgv), else itself."""
        if t.kind not in ("msg", "msgs"):
            return t
        if t.end is not None:
            raise TemplateUnsupported("a slice of the messages with an end as a value")
        p = self.p
        call = "msgv" if t.kind == "msg" else "msgsv"
        self.helpers.add(call)
        # (the keys: p_mnames, see runtime.api: its address marks a message's dict)
        return _T("jv", f"{p}_{call}(st, &o, {t.c}, {p}_mnames, {len(self.fields)})")

    def _container(self, items: list[str], k: int) -> _T:
        """The list (*k* 4) or dict (5: its keys and values in turn) of
        *items* (C values) in scratch; what the items allocate at its top
        (P_lit before them, see P_list: an append in a for stays linear)."""
        p = self.p
        if not items:
            return _T("jv", f"(struct {p}_v){{0, 0, {k}}}")
        self.helpers.add("list")
        n = len(items) // (2 if k == 5 else 1)
        values = f"(const struct {p}_v[]){{{', '.join(items)}}}"
        return _T("jv", f"{p}_list(&o, ({p}_lit(&o), {values}), {n}, {k})")

    def _item_value(self, x: ir.Expr, what: str) -> str:
        """The value (a C ``struct <p>_v``) of item *x* of a list or dict
        (*what*): a string (none, undefined), a value of the tools, a list,
        a dict as is; a + b of strings one string in scratch (a join of its
        parts); an int, a bool its JSON text (kind 3; of an int known only
        at the render in scratch); a float constant its JSON text (Python's
        repr: as a value of the tools, see _float_text)."""
        if isinstance(x, ir.Const) and type(x.value) is float:
            data = _float_text(x.value).encode()
            return f"(struct {self.p}_v){{{c_string(data)}, {len(data)}, 3}}"
        return self._as_jv(self._as_value(self.jexpr(x)), what)

    def _as_jv(self, t: _T, what: str) -> str:
        """*t* as a value (see _item_value; *what* names its use where it
        has none)."""
        p = self.p
        if t.kind == "cat":
            return self._joined(t)
        if t.kind in ("str", "jv"):
            return t.c
        if t.kind == "int" and re.fullmatch(r"-?\d+L", t.c):
            digits = t.c[:-1]
            return f"(struct {p}_v){{{c_string(digits.encode())}, {len(digits)}, 3}}"
        if t.kind == "bool":
            yes, no = (f"(struct {p}_v){{\"{w}\", {len(w)}, 3}}" for w in ("true", "false"))
            return f"(({t.c}) ? {yes} : {no})"
        if t.kind in ("int", "iu"):  # (iu: undefined, see _UNDEF_INT)
            self.helpers.add("jlong")
            return f"{p}_jlong(&o, {t.c})"
        if t.kind == "strs":  # a split's pieces: a list of strings (see P_plist)
            return self._plist(t, False)
        raise TemplateUnsupported(f"{what} of {_kind(t)}")

    def _plist(self, t: _T, untupled: bool) -> str:
        """A split's pieces (kind strs) as a list of strings (P_plist); of
        partition, rpartition (Python's tuple: its repr not a list's) only
        where *untupled* (see _UNTUPLED)."""
        assert t.sep is not None
        if t.part and not untupled:
            raise TemplateUnsupported("a partition's pieces (a tuple) as a value")
        self.helpers.add("plist")
        return f"{self.p}_plist(&o, {self._split_args(t)})"

    @staticmethod
    def _split_args(t: _T) -> str:
        """The arguments of P_plist, P_pin of a split's pieces *t* (the
        string, its mode, separator, maxsplit, keepends: see P_pcount)."""
        assert t.sep is not None
        if t.part:
            mode = 4 + t.part
        elif t.keep is not None:
            mode = 4
        else:
            mode = (2 if t.rev else 0) + (t.sep == b"")
        keep = "true" if t.keep else "false"
        return f"{t.c}, {mode}, {c_string(t.sep)}, {len(t.sep)}, {t.msplit}L, {keep}"

    def _expr_MacroCall(self, e: ir.MacroCall) -> _T:
        """The output of a macro's body (folded in the context of the
        call) as an expression: a concatenation of its texts and outputs,
        an ``if`` a conditional of its branches' (else refused).  An
        argument that may fail is evaluated with the first part (Jinja
        evaluates the arguments at the call; the error flag their only
        effect; of a message its index).  The bindings of its ``set``
        statements end with the call (it is translated again where a
        parameter bound to it is read)."""
        if id(e) in self.hoisted:  # (captured before: see _hoist)
            return self.hoisted[id(e)]
        self._acting_args(e)
        sets = [s.sym for s in e.body if isinstance(s, ir.Set)]
        saved = [(sym, self.vars.get(sym), self.sure.get(sym)) for sym in sets]
        try:
            parts = self._body_parts(e.name, e.body) or [self._literal("")]
        finally:
            for sym, var, sure in reversed(saved):
                if var is None:
                    self.vars.pop(sym, None)
                    self.sure.pop(sym, None)
                else:
                    self.vars[sym] = var
                    self.sure[sym] = bool(sure)
        for a in e.args:
            if self.values.get(a, TOP).err:
                t = self.jexpr(a)  # (a value of the tools: read as one, not as a string)
                if t.kind == "cat":
                    t = _T("str", ", ".join(f"(void)({x.c})" for x in self._string_parts([t])))
                elif t.kind not in ("str", "jv", "int", "bool", "msg"):  # (a message: its index)
                    raise TemplateUnsupported(f"{_named(e.name)} of an argument maybe failing")
                parts[0] = _T("str", f"((void)({t.c}), {parts[0].c})")
        return parts[0] if len(parts) == 1 else _T("cat", "", parts=parts)

    def _acting_args(self, e: ir.MacroCall) -> None:
        """Refuse call *e* of an argument with a call in it acting (a
        namespace attribute set, in its body or a call of it; see
        fold._acts) other than those evaluated first (ir.first_calls: in
        order, captured before or in place): Jinja acts at the call, the
        body reads an argument where (if) it is used.  The bodies of the
        calls evaluated first act where Jinja evaluates them."""
        first = {id(c) for c in ir.first_calls(e)}
        for a in e.args:
            for x in _arg_calls(a):
                if id(x) not in first and _acts(x):
                    raise TemplateUnsupported(f"{_named(e.name)} of an argument acting")
        # (an argument reading a namespace attribute the body sets: Jinja's
        # the value at the call, the body's read where used)
        sets = _attrs_set(e.body)
        if sets and any(_attrs_read(a) & sets or None in sets and _attrs_read(a)
                        for a in e.args):
            raise TemplateUnsupported(
                f"{_named(e.name)} of an argument reading a namespace attribute it sets")

    def _macro_out(self, e: ir.MacroCall) -> None:
        """An output of a macro call alone (its body not one expression, see
        :meth:`_body_parts`): its body in place, as statements (Jinja
        writes the call's output where the body would; an error fails the
        render all the same).  An argument that may fail is evaluated
        first (Jinja evaluates them at the call; a message: its index).  A namespace attribute
        set in it is set there (as in the analysis, see _first)."""
        self._acting_args(e)
        for a in e.args:
            if self.values.get(a, TOP).err:
                t = self.jexpr(a)  # (as in _expr_MacroCall)
                if t.kind not in ("str", "jv", "cat", "int", "bool", "msg"):  # (as there)
                    raise TemplateUnsupported(f"{_named(e.name)} of an argument maybe failing")
                for x in (t.pieces() if t.kind == "cat" else [t]):
                    self.emit(f"(void)({x.c});")
        sets = [s.sym for s in ir.walk(e.body) if isinstance(s, ir.Set)]
        saved = [(sym, self.vars.get(sym), self.sure.get(sym)) for sym in sets]
        self.body_frames.append(_Frame(len(self.lines), indent=self.indent))
        try:
            self.indent -= 1  # (block: one level in)
            self.bodies += 1
            self.block(e.body)
        finally:
            self.bodies -= 1
            self.indent += 1
            self.body_frames.pop()
            for sym, var, sure in reversed(saved):
                if var is None:
                    self.vars.pop(sym, None)
                    self.sure.pop(sym, None)
                else:
                    self.vars[sym] = var
                    self.sure[sym] = bool(sure)

    def _body_parts(self, name: str, stmts: list[ir.Stmt], top: bool = True) -> list[_T]:
        """The parts (kind str) of the output of *stmts* of macro *name*
        (*top*: its body, not a branch).  A ``set`` in the body binds the
        symbol to the value's C expression (each read evaluates it: no
        effect but the error flag; it may fail: evaluated here too)."""
        parts: list[_T] = []
        empty = _T("str", f"(struct {self.p}_v){{\"\", 0, 2}}")
        for s in stmts:
            if isinstance(s, ir.Text):
                if s.data:
                    parts.append(self._literal(s.data.decode("utf-8")))
            elif isinstance(s, ir.Out):
                t = self._string_filter(s.expr, f"{_named(name)} output")  # (a value: its str)
                if t.kind == "acc":
                    raise TemplateUnsupported(
                        f"{_named(name)} output of a growing namespace string")
                parts += t.pieces()
            elif isinstance(s, ir.If):  # part by part (as a if c else b)
                (test, body), rest = s.branches[0], s.branches[1:]
                c = self.truth(test)
                pa = self._body_parts(name, body, False)
                pb = self._body_parts(name, [ir.If(rest, s.orelse)] if rest else s.orelse, False)
                n = max(len(pa), len(pb))
                if not n and self.values.get(test, TOP).err:  # no output: its test's effect
                    parts.append(_T("str", f"((void)({c}), {empty.c})"))
                pa, pb = pa + [empty] * (n - len(pa)), pb + [empty] * (n - len(pb))
                parts += [_T("str", f"({c} ? {x.c} : {y.c})") for x, y in zip(pa, pb)]
            elif isinstance(s, ir.Set) and top and not isinstance(s.expr, ir.Namespace):
                if self._kept(s.expr) and (
                        self.values[s.expr].kinds & {"slist", "list"}
                        or any(isinstance(x, (ir.List, ir.Dict, ir.DictOf))
                               for x in ir.exprs(s.expr))):
                    # (of a call not evaluated first, see _as_parts: built at
                    # each read)
                    raise TemplateUnsupported(
                        f"{_named(name)} set of a list, a dict in an expression")
                t = self.jexpr(s.expr)  # (a value of the tools: kept, read again)
                if t.kind not in ("str", "jv", "cat", "int", "bool", "cond"):
                    raise TemplateUnsupported(f"{_named(name)} set of {t.kind}")
                if self.values.get(s.expr, TOP).err:
                    c = ", ".join(f"(void)({x.c})" for x in t.pieces()) if t.kind == "cat" \
                        else f"(void)({t.c})"
                    parts.append(_T("str", f"({c}, {empty.c})"))
                self.vars[s.sym] = t
                self.sure[s.sym] = True
            elif isinstance(s, ir.UnsupportedStmt):
                raise TemplateUnsupported(s.reason)
            else:
                kind = type(s).__name__.lower()
                raise TemplateUnsupported(f"{_named(name)} with a {kind} left after folding")
        return parts

    def _expr_Getattr(self, e: ir.Getattr) -> _T:
        return self._item(self.jexpr(e.obj), e.attr, None)

    def _expr_Getitem(self, e: ir.Getitem) -> _T:
        if isinstance(e.obj, ir.Item) and "member" in self.counters[e.obj.loop] \
                and isinstance(e.key, ir.Const) and e.key.value in (0, 1) \
                and not isinstance(e.key.value, bool):  # of a for over items(): key, value
            loop = self.counters[e.obj.loop]
            return _T("jv", loop["item"] if e.key.value == 0 else loop["member"])
        if isinstance(e.obj, ir.Item) and "unpack" in self.counters[e.obj.loop]:
            # of a for unpacking its items (see lower): the element of a target
            loop = self.counters[e.obj.loop]
            assert isinstance(e.key, ir.Const) and isinstance(e.key.value, int)
            return _T("jv", f"{self.p}_junpack(&o, {loop['item']}, {e.key.value}, "
                            f"{loop['unpack']})")
        kinds = self.values.get(e.obj, TOP).kinds
        if e.of_filter in ("reverse_str", "reverse_jstr") \
                or e.of_filter == "reverse" and "str" in kinds \
                and reversible_str(kinds):  # of a string its code points last to first
            # (also iterated: of a filter that iterates it, see lower._operand)
            if not reversible_str(kinds, e.of_filter == "reverse_jstr"):  # (see analyze)
                raise TemplateUnsupported("filter reverse of " + " and ".join(sorted(kinds)))
            obj = self.jexpr(e.obj)
            obj = self._one(obj)  # (a + b of strings: one, in scratch)
            if obj.kind == "jv":  # (of a value of the tools not a string: the error flag)
                self.helpers.add("jrev")
                return _T("str", f"{self.p}_jrev(&o, {obj.c})")
            if obj.kind != "str":
                raise TemplateUnsupported(f"filter reverse of {obj.kind}")
            self.helpers.add("jslice")  # (of none, undefined the error flag)
            return _T("str", f"{self.p}_jslice(&o, {obj.c}, 0L, 0, 0L, 0, -1L, 1)")
        if kinds == {"strs"} and isinstance(e.key, ir.Slice):
            # A split's pieces sliced (reversed where iterated): their list's
            # slice (P_jslice; of a partition, a tuple, where its repr is not
            # taken: see _plist)
            obj = self.jexpr(e.obj)
            if obj.kind == "strs":
                untupled = e.of_filter == "reverse" or id(e) in self.untupled
                return self._item(_T("jv", self._plist(obj, untupled)), None, e.key)
        if e.of_filter == "reverse" and not reversible(kinds):  # (see analyze)
            raise TemplateUnsupported("filter reverse of " + " and ".join(sorted(kinds)))
        if e.of_filter == "reverse" and kinds not in ({"msgs"}, {"strs"}) \
                and not kinds <= {"list", "slist"}:  # (of a value of the tools: see analyze)
            return self._jreversed(self.jexpr(e.obj))
        filt = "" if e.of_filter == "reverse" else e.of_filter  # (else as x[::-1])
        if filt == "last" and generator(e.obj):  # (Python's reversed of it: see analyze)
            self.helpers.add("fail")
            return _T("jv", f"{self.p}_fail(&o)")
        if filt and kinds == {"sel"} \
                and self.values.get(e.obj, TOP).value == ():  # (an empty selection)
            return self._undefined()
        g = self._generated(e.obj, head=True) if filt == "first" else None
        if g is not None:  # (Jinja's next(iter(g)): its first item, see _generated)
            self.helpers.add("jfl")
            return _T("jv", f"{self.p}_jfl(&o, {g.c}, false)")
        if filt and kinds == {"sel"}:  # its message 0 / -1, st->n (undefined) if none
            sel = self.jexpr(e.obj)
            self.helpers |= {"sel_ok", "sel_at"}
            k = "0L" if filt == "first" else "-1L"
            return _T("msg", f"{self.p}_sel_at(st, {sel.c}, {k}, {sel.spec})")
        if filt and not first_last(kinds):  # (see analyze)
            raise TemplateUnsupported(f"filter {filt} of " + " and ".join(sorted(kinds)))
        obj = self.jexpr(e.obj)
        grown = obj.kind in ("acc", "segs")  # (a string: its appends' check)
        obj = self._copied(obj)  # (a growing string: its string here)
        if filt and obj.kind in ("str", "cat"):  # | first, | last of a string
            obj = self._one(obj)  # (a + b of strings: one, in scratch)
            self.helpers |= {"char", "fchar"}
            return _T("str", f"{self.p}_fchar(&o, {obj.c}, "
                             f"{'0L' if filt == 'first' else '-1L'})")
        if filt and obj.kind == "jv":  # | first, | last of a value of the tools
            self.helpers.add("jfl")
            return _T("jv", f"{self.p}_jfl(&o, {obj.c}, "
                            f"{'false' if filt == 'first' else 'true'})")
        if obj.kind == "cat" and isinstance(e.key, ir.Slice):  # (a + b of strings: one)
            obj = self._one(obj)
        if obj.kind == "str" and isinstance(e.key, ir.Slice) and not grown \
                and "none" in self.values.get(e.obj, TOP).kinds:
            # Python's error, but Jinja's optimizer folds a constant
            # expression by its getitem (undefined)
            raise TemplateUnsupported("slice of none")
        key = e.key.value if isinstance(e.key, ir.Const) and isinstance(e.key.value, str) \
            else None
        return self._item(obj, key, e.key)

    def _item(self, obj: _T, key: str | None, arg: ir.Expr | None) -> _T:
        """``obj.key`` (*arg* None) or ``obj[arg]`` (*key*: a string
        constant *arg*)."""
        if obj.kind == "jv":
            return self._json_item(obj, key, arg)
        if obj.kind == "msgn" and key is not None:  # of none undefined (Jinja's getattr)
            if not _VAR.fullmatch(obj.c):  # (read twice)
                raise TemplateUnsupported(f"attribute {key} of a message or none not a variable")
            t = self._item(_T("msg", obj.c), key, arg)
            if t.kind not in ("str", "jv"):
                raise TemplateUnsupported(f"attribute {key} of a message or none")
            return _T(t.kind, f"({obj.c} == {_NONE_MSG} ? (struct {self.p}_v){{0, 0, 0}} "
                              f": {t.c})")
        if obj.kind == "ns" and arg is None:
            attrs = self.ns[obj.c]
            if key not in attrs:  # Jinja: undefined
                return self._undefined()
            return attrs[key]
        if obj.kind == "msg" and key is not None:
            if hasattr(dict, key):  # Jinja: the dict's method (of a key set: its value)
                raise TemplateUnsupported(f"attribute {key} of a message")
            if key not in self.fields:  # the C API sets none of the others: undefined
                if re.fullmatch(r"i\d+", obj.c):  # a for's message: in range
                    return self._undefined()
                self.helpers.add("nofield")
                return _T("str", f"{self.p}_nofield(st, &o, {obj.c})")
            if key in runtime.JSON_FIELDS:  # a JSON value (chat_set_json's)
                self.helpers.add("jfield")
                return _T("jv", f"{self.p}_jfield(st, &o, {obj.c}, {self.fields.index(key)})")
            self.helpers.add("field")
            return _T("str", f"{self.p}_field(st, &o, {obj.c}, {self.fields.index(key)})")
        if obj.kind == "msgs" and arg is not None:
            return self._msgs_item(obj, arg)
        if obj.kind == "sel" and arg is not None:  # (of one not a list: undefined)
            k = self.expr(arg)
            if k.kind != "int":
                raise TemplateUnsupported(f"index of a selection of {k.kind}")
            if not obj.listed:
                return _T("msg", "st->n")
            self.helpers |= {"sel_ok", "sel_at"}
            return _T("msg", f"{self.p}_sel_at(st, {obj.c}, {k.c}, {obj.spec})")
        if obj.kind == "loop" and arg is None:
            assert obj.loop is not None
            i, start, n = obj.loop["i"], obj.loop["start"], obj.loop["n"]
            # From the first message: its index above start; reversed (from
            # the last): its index below n (st->n; of the tools their items).
            pos, rest = f"{n} - 1 - {i}", f"{i} - {start}"
            if not obj.loop["rev"]:
                pos, rest = rest, pos
            length = f"{n} - {start}"
            if "pos" in obj.loop:  # of a for's items the test passes
                pos, rest, length = obj.loop["pos"], obj.loop["rest"], obj.loop["len"]
            attrs = {
                "index0": f"(long)({pos})", "index": f"(long)({pos} + 1)",
                "length": f"(long)({length})",
                "revindex0": f"(long)({rest})", "revindex": f"(long)({rest} + 1)",
            }
            if key in attrs:
                return _T("int", attrs[key])
            if key == "first":
                return _T("bool", f"({pos} == 0)")
            if key == "last":
                return _T("bool", f"({rest} == 0)")
            if key in ("previtem", "nextitem") and obj.loop.get("msgs"):  # of the messages
                # The message before, after (st->n: undefined, at the first,
                # the last); of a for ... if the one it passed last (r{d}),
                # not the next one that passes (not translated).
                if key == "nextitem" and "pos" in obj.loop:
                    raise TemplateUnsupported("loop.nextitem of a for with a test")
                if "prev" in obj.loop:
                    return _T("msg", obj.loop["prev"])
                step = "+" if (key == "nextitem") != obj.loop["rev"] else "-"
                end = rest if key == "nextitem" else pos
                return _T("msg", f"({end} == 0 ? st->n : {i} {step} 1)")
            if key in obj.loop.get("jprev", {}):  # of a value of the tools (see _json_for)
                return _T("jv", obj.loop["jprev"][key])
            raise TemplateUnsupported(f"loop.{key}")
        if obj.kind == "str" and key is not None and no_attribute(key):
            # A string's (none's) attribute it lacks: undefined; of undefined
            # Jinja's error.
            self.helpers.add("noattr")
            return _T("str", f"{self.p}_noattr(&o, {obj.c})")
        if obj.kind == "strs" and arg is not None and key is None:
            k = self.expr(arg)
            if k.kind == "int":  # piece k of a split (from the end if negative)
                sep = obj.sep
                assert sep is not None
                if obj.part:  # (of partition, rpartition)
                    self.helpers.add("part")
                    last = "true" if obj.part == 2 else "false"
                    return _T("str", f"{self.p}_part(&o, {obj.c}, {c_string(sep)}, {len(sep)}, "
                                     f"{k.c}, {last})")
                if obj.keep is not None:  # (of splitlines)
                    self.helpers.add("lines")
                    keep = "true" if obj.keep else "false"
                    return _T("str", f"{self.p}_lines(&o, {obj.c}, {k.c}, {keep})")
                if sep == b"":  # (of whitespace)
                    name = "rwsplit" if obj.rev else "wsplit"
                    self.helpers |= {"wsplit", name}
                    return _T("str", f"{self.p}_{name}(&o, {obj.c}, {k.c}, {obj.msplit}L)")
                name = "rsplit" if obj.rev else "split"
                self.helpers.add(name)
                return _T("str", f"{self.p}_{name}(&o, {obj.c}, {c_string(sep)}, {len(sep)}, "
                                 f"{k.c}, {obj.msplit}L)")
        if obj.kind == "str" and isinstance(arg, ir.Slice):  # code points a to b
            step = not absent(arg.step)  # (in steps: P_jslice)
            bounds = []
            for x in (arg.start, arg.stop) + ((arg.step,) if step else ()):
                if x is None or absent(x):
                    bounds += ["0L", "0"]
                    continue
                t = self.expr(x)
                if t.kind != "int":
                    raise TemplateUnsupported(f"slice of a string by {t.kind}")
                bounds += [t.c, "1"]
            name = "jslice" if step else "slice"
            self.helpers.add(name)
            return _T("str", f"{self.p}_{name}(&o, {obj.c}, {', '.join(bounds)})")
        if obj.kind == "str" and arg is not None and key is None:
            k = self.jexpr(arg)
            if k.kind == "jv":  # (a value: Jinja's getitem, see P_jmidx)
                self.helpers.add("jmidx")
                k = _T("int", f"{self.p}_jmidx(&o, {k.c}, true)")
            if k.kind == "int":  # its code point k (from the end if negative)
                self.helpers.add("char")
                return _T("str", f"{self.p}_char(&o, {obj.c}, {k.c})")
        what = (key if key is not None else repr(arg.value) if isinstance(arg, ir.Const)
                else _jinja_type(arg) if arg is not None else "")
        raise TemplateUnsupported(f"[{what}] of {obj.kind}")

    def _json_item(self, obj: _T, key: str | None, arg: ir.Expr | None) -> _T:
        """``obj.key`` / ``obj[arg]`` of a value of the tools: an object's
        member (a string constant), an array's element (an int)."""
        p = self.p
        if key is not None:
            if key.startswith("_"):  # (the sandbox's)
                raise TemplateUnsupported(f"attribute {key} of a value of the tools")
            data = key.encode("utf-8")
            codes = _method_codes(key)
            if codes:  # a method of some value (see P_jattr)
                self.helpers.add("jattr")
                return _T("jv", f"{p}_jattr(&o, {obj.c}, {c_string(data)}, {len(data)}, "
                                f"{'true' if arg is not None else 'false'}, {codes}u)")
            self.helpers.add("jget")
            return _T("jv", f"{p}_jget(&o, {obj.c}, {c_string(data)}, {len(data)})")
        if arg is not None and not isinstance(arg, ir.Slice):
            k = self.jexpr(arg)
            if k.kind == "int":
                self.helpers.add("jidx")
                return _T("jv", f"{p}_jidx(&o, {obj.c}, {k.c})")
            k = self._one(k)  # (a + b of strings: one)
            if k.kind in ("str", "jv"):  # (known at the render: see P_jgetk)
                self.helpers.add("jgetk")
                return _T("jv", f"{p}_jgetk(&o, {obj.c}, {k.c})")
            raise TemplateUnsupported(f"item of a value of the tools by {k.kind}")
        if isinstance(arg, ir.Slice):  # Python's subscript (see P_jslice)
            bounds = []
            for x in (arg.start, arg.stop, arg.step):
                if x is None or absent(x):
                    bounds += ["0L", "0"]
                    continue
                t = self.expr(x)
                if t.kind != "int":
                    raise TemplateUnsupported(f"slice of a value of the tools by {t.kind}")
                bounds += [t.c, "1"]
            self.helpers.add("jslice")
            return _T("jv", f"{p}_jslice(&o, {obj.c}, {', '.join(bounds)})")
        raise TemplateUnsupported("item of a value of the tools")

    def _string_filter(self, x: ir.Expr, what: str) -> _T:
        """Jinja's string of *x* (*what* of it): of a value of the tools, of
        mixed kinds Python's str (P_jsv), else see _str_of."""
        t = self._copied(self.jexpr(x))  # (a growing string: its string here)
        if t.kind == "jv":
            self.helpers.add("jsv")
            return _T("str", f"{self.p}_jsv(&o, {t.c})", string=True)
        return self._str_of(self._narrow(t), what, x)

    def _joined(self, t: _T) -> str:
        """The string *t* (kind cat: a + b of strings) as one, in scratch
        (a join of its parts); of a variable set to none or undefined (its
        first part's kind, see _expr_Test) that, not "None" or ""."""
        p = self.p
        self.helpers.add("join")
        parts = ", ".join(q.c for q in t.pieces())
        joined = (f"{p}_join(&o, (struct {p}_v){{(const char *)(const void *)"
                  f"(const struct {p}_v[]){{{parts}}}, {len(t.pieces())}, 4}}, "
                  f"(struct {p}_v){{\"\", 0, 2}})")
        if t.c in self.parts:  # (a variable)
            return f"({t.c}[0].k < 2 ? {t.c}[0] : {joined})"
        return joined

    def _jmcmp(self, a: _T, b: _T, op: str) -> _T:
        """Python's a == b, a in b (op) of a value of the tools and a
        message, the messages from an index on (see P_jmcmp)."""
        if op not in ("eq", "ne", "in", "notin"):
            raise TemplateUnsupported(f"comparison {op} of {a.kind} and {b.kind}")
        v, m = (a, b) if a.kind == "jv" else (b, a)
        how = (0 if op in ("eq", "ne") else 2 if v is a else 4) + (m.kind == "msgs")
        p = self.p
        self.helpers.add("jmcmp")
        c = f"{p}_jmcmp(st, &o, {v.c}, {m.c}, {p}_mnames, {len(self.fields)}, {how})"
        return _T("bool", c if op in ("eq", "in") else f"!{c}")

    def _split_eq(self, a: _T, b: _T) -> str:
        """C condition: Python's a == b of a split's pieces (kind strs) and
        a list (a value, another split's pieces: piece by piece, see P_peq,
        P_peqp); a string, a number (maybe undefined), a bool, none,
        undefined, a message, the messages never equal, a partition's (a
        tuple) never a list; both evaluated (either may fail)."""
        t, other = (a, b) if a.kind == "strs" else (b, a)
        if other.kind == "strs" and bool(t.part) == bool(other.part):
            if t.part:
                raise TemplateUnsupported("comparison eq of two partitions")
            self.helpers.add("peqp")
            x, y = (self._split_args(u) for u in (a, b))
            return f"{self.p}_peqp(&o, {x}, {y})"
        if other.kind in ("jv", "str") and not t.part:
            self.helpers.add("peq")
            return f"{self.p}_peq(&o, {self._split_args(t)}, {other.c})"
        if other.kind in ("strs", "jv", "str", "cat", "int", "iu", "bool", "msg", "msgs"):
            x, y = (f"((void)({u.c}), false)" if u.kind in ("jv", "str", "iu")
                    else self._never(u, "comparison eq") for u in (a, b))
            return f"((void){x}, {y})"
        raise TemplateUnsupported(f"comparison eq of {a.kind} and {b.kind}")

    def _jcat(self, a: _T, v: _T, contains: bool) -> str:
        """C bool: Python's a == v (*contains*: a in v) of a string *a* (kind
        cat) and a value *v*: by its parts, joined only against a container
        (in scratch, given back after; see P_jcat)."""
        self.helpers.add("jcat")
        return (f"{self.p}_jcat(&o, {self._array(a)}, {v.c}, "
                f"{'true' if contains else 'false'})")

    def _grown(self, t: _T) -> _T:
        """The string *t* (kind cat: a + b of strings) as one, in scratch:
        past its first part where that was allocated last (a string grown
        by itself + strings: linear), else joined."""
        p = self.p
        self.helpers.add("grow")
        parts = ", ".join(q.c for q in t.pieces())
        return _T("str", f"{p}_grow(&o, (const struct {p}_v[]){{{parts}}}, {len(t.pieces())})")

    def _narrow(self, t: _T) -> _T:
        """*t* where a string is taken (see :meth:`expr`)."""
        if t.kind == "jv":
            self.helpers.add("js")
            return _T("str", f"{self.p}_js(&o, {t.c})")
        return t

    def _json_opts(self, e: ir.Filter) -> tuple[int, bool, str, bool]:
        """tojson's indent (none: -1), ensure_ascii, separators (C: an
        array of the item and the key separator, NULL: json.dumps' default)
        and sort_keys of a value."""
        ascii_ = json_options(e)
        if ascii_ is None:
            raise TemplateUnsupported("filter tojson with options not known")
        sort = e.kwargs.get("sort_keys")  # (json_options: a bool constant)
        indent = e.kwargs.get("indent")  # (json_options: an int constant or none)
        k = indent.value if isinstance(indent, ir.Const) else None
        if isinstance(k, int) and k > 4096:  # (its spaces per line: a constant bound)
            raise TemplateUnsupported(f"filter tojson with indent {k}")
        seps = json_separators(e)
        sep = "NULL"
        if seps is not None:
            a, b = (x.encode("utf-8") for x in seps)
            if max(len(a), len(b)) > LITERAL_MAX:
                raise TemplateUnsupported(f"filter tojson with a separator longer than "
                                          f"{LITERAL_MAX} bytes")
            sep = f"(const struct {self.p}_v[]){{{{{c_string(a)}, {len(a)}, 2}}, " \
                  f"{{{c_string(b)}, {len(b)}, 2}}}}"
        return (max(k, 0) if isinstance(k, int) else -1), ascii_, sep, \
            isinstance(sort, ir.Const) and sort.value is True

    def _to(self, start: str, to: tuple[str, str, str]) -> str:
        """The end of a slice of the messages from *start* (C; see _T.to)."""
        return f"{self.p}_to({start}, {', '.join(to)})"

    @staticmethod
    def _number(t: _T) -> str:
        """*t* (an int, a bool, a message index, the messages) evaluated as
        a number (C): of a slice of the messages with an end its end too
        (its stop may fail)."""
        return t.c if t.end is None else f"{t.c} + {t.end}"

    @staticmethod
    def _end(t: _T) -> str:
        """The index past the last of the messages *t* (C)."""
        return "st->n" if t.end is None else t.end

    def _msgs_item(self, obj: _T, arg: ir.Expr) -> _T:
        """``messages[k]`` (a message: its index, st->n when out of range,
        undefined in Jinja; k a value: see P_jmidx) and ``messages[k:]`` (k < 0: from the end)."""
        def const(e):  # an int constant (-k: Neg(k))
            sign = ""
            if isinstance(e, ir.Neg):
                e, sign = e.operand, "-"
            if isinstance(e, ir.Const) and type(e.value) is int:
                return sign + self._expr_Const(e).c if e.value else "0L"
            return None
        if isinstance(arg, ir.Slice):
            if arg.step is not None:
                raise TemplateUnsupported("slice of the messages with a step")

            def bound(x: ir.Expr | None, what: str) -> str | None:
                if x is None or isinstance(x, ir.Const) and x.value is None:
                    return None
                k = const(x)
                if k is None:  # an int known at the render (undefined: Jinja's
                    # error), a bool (Python's int)
                    if self.values.get(x, TOP).kinds == {"bool"}:
                        t = _T("int", f"({self.truth(x)} ? 1L : 0L)")
                    else:
                        t = self._int(self.expr(x), x)
                    if t.kind != "int":
                        raise TemplateUnsupported(f"slice of the messages {what} {t.kind}")
                    k = t.c
                return k
            # (Jinja evaluates the start first, then the stop)
            start, stop = bound(arg.start, "from"), bound(arg.stop, "to")
            end = self._end(obj)
            c = obj.c
            if start is not None:
                self.helpers.add("from")
                c = f"{self.p}_from({obj.c}, {end}, {start})"
            if stop is None:
                return _T("msgs", c, end=obj.end, to=obj.to)
            if not (obj.c == "0" or _VAR.fullmatch(obj.c)) \
                    or not (obj.end is None or _VAR.fullmatch(obj.end)):
                # (its bounds' C expressions repeated in its end: of nested
                # slices without a variable growing twofold per slice)
                raise TemplateUnsupported("slice with an end of a slice of the messages "
                                          "not in a variable")
            self.helpers |= {"from", "to"}
            to = (obj.c, end, stop)
            return _T("msgs", c, end=self._to(c, to), to=to)
        k = const(arg)
        if k is None:  # an int known at the render, a bool (Python's int)
            if self.values.get(arg, TOP).kinds == {"bool"}:
                t = _T("int", f"({self.truth(arg)} ? 1L : 0L)")
            else:
                t = self.jexpr(arg)
            if t.kind == "jv":  # (a value: Jinja's getitem, see P_jmidx)
                self.helpers.add("jmidx")
                t = _T("int", f"{self.p}_jmidx(&o, {t.c}, false)")
            if t.kind not in ("int", "iu"):
                raise TemplateUnsupported(f"index of the messages of {t.kind}")
            k = t.c  # (iu: undefined _UNDEF_INT out of range: Jinja's undefined)
        self.helpers.add("at")
        return _T("msg", f"{self.p}_at(st, {obj.c}, {self._end(obj)}, {k})")

    def _view(self, e: ir.Expr, use: str = "list") -> _T | None:
        """``x.keys()``, ``x.values()`` of a value of the tools (an object, a
        dict; else Python's error): the list of its keys, its values (see
        P_jview), where a dict view acts as that list (a for, in, length,
        list, join); else None.  *use* "in": of keys() the object itself
        (its keys), "length": its count (see P_jitems), in no scratch; of
        ``x.items()`` only "length" (its pairs as a value not translated:
        Python's tuples)."""
        if not (isinstance(e, ir.Method) and not e.args and not e.kwargs
                and (e.name in ("keys", "values") or e.name == "items" and use == "length")):
            return None
        obj = self.jexpr(e.obj)
        if obj.kind != "jv":
            raise TemplateUnsupported(f"method {e.name} of {obj.kind}")
        if use == "length":
            self.helpers.add("jitems")
            return _T("int", f"(long){self.p}_jitems(&o, {obj.c})")
        if use == "in" and e.name == "keys":
            self.helpers.add("jobj")
            return _T("jv", f"{self.p}_jobj(&o, {obj.c})")
        self.helpers.add("jview")
        values = "true" if e.name == "values" else "false"
        return _T("jv", f"{self.p}_jview(&o, {obj.c}, {values})")

    def _viewed(self, e: ir.Expr, use: str = "list") -> _T:
        """jexpr of *e*, a dict view (see _view), a generator (map, unique,
        selectattr of a value: see _generated; iterated once, Python's
        list of it its items) as its list.  ``| items`` as a value not
        translated: its items iterated once.  Of *use* "in" a generator not
        translated: Python's in stops at the first equal item (a later
        item's error not raised; the list: all built)."""
        if self.values.get(e, TOP).gen:
            raise TemplateUnsupported(f"a generator (| items as a value) iterated ({use})")
        g = self._generated(e)
        if g is not None and use == "in":
            raise TemplateUnsupported("in of a generator (Jinja's: up to the first equal item)")
        if g is not None:
            return g
        t = self._view(e, use)
        return self.jexpr(e) if t is None else t

    def _expr_Method(self, e: ir.Method) -> _T:
        """A str method (see string_method) of a string; of none or
        undefined Jinja's error."""
        if e.name == "get" and self.jexpr(e.obj).kind in ("jv", "msg"):
            # not of a mapping (see Lowering._get; of a message undefined):
            # Jinja's error
            self.helpers.add("fail")
            return _T("jv", f"{self.p}_fail(&o)")
        t = self._copied(self.expr(e.obj))  # (a growing string: its string here)
        if t.kind == "cat" and string_method(e) is not None:  # (a + b of strings: one)
            t = _T("str", self._joined(t))
        if e.name == "replace" and string_method(e) is not None and t.kind == "str":
            return self._replace_method(e, t)
        if string_method(e) is None or t.kind != "str":
            raise TemplateUnsupported(f"method {e.name} of {t.kind}")
        if e.name in ("count", "index") and not stringish(self.values.get(e.obj, TOP)):
            # (of a list Python's list.count / list.index, not str's; any
            # other str method of a value of the tools: of a string its
            # string, else Jinja's error, see P_mstr)
            raise TemplateUnsupported(f"method {e.name} of a value of the tools")
        if e.name == "join":  # (P_sjoin: each item a string)
            items = self._viewed(e.args[0])  # (of a string its characters)
            items = self._one(items)  # (a string of parts: one)
            if items.kind not in ("jv", "str"):
                raise TemplateUnsupported(f"method join of {_kind(items)}")
            self.helpers.add("sjoin")
            return _T("str", f"{self.p}_sjoin(&o, {t.c}, {items.c})", string=True)
        if e.name in ("ljust", "rjust", "center", "zfill"):  # (P_pad, in scratch)
            return self._pad_method(e, t)
        if e.name == "expandtabs":  # (P_etabs, in scratch)
            return self._etabs_method(e, t)
        if e.name in ("partition", "rpartition"):  # its three pieces, as a split's
            sep = cast(str, cast(ir.Const, e.args[0]).value).encode("utf-8")
            return _T("strs", t.c, sep=sep, part=1 if e.name == "partition" else 2)
        if e.name == "splitlines":  # its lines, as a split's pieces (sep unused)
            return _T("strs", t.c, sep=b"\n", keep=splitlines_keep(e))
        arg = e.args[0].value if e.args and isinstance(e.args[0], ir.Const) else None
        assert arg is None or isinstance(arg, str)  # (see string_method)
        if e.name in ("split", "rsplit"):  # its pieces: indexed (_item), in a for, length
            msplit = split_max(e)
            assert msplit is not None  # (see string_method)
            # (sep b"": of whitespace, see P_wnext; a separator is never empty)
            sep = b"" if arg is None else arg.encode("utf-8")
            # rsplit of every separator: split's pieces where the separators
            # found right to left are those found left to right: of
            # whitespace (its runs), of a separator without a border (a
            # proper prefix its suffix: its matches never overlap).
            rev = e.name == "rsplit" and not (msplit < 0 and not _bordered(sep))
            return _T("strs", t.c, sep=sep, msplit=msplit, rev=rev)
        if e.name in ("startswith", "endswith"):
            self.helpers.add("affix")
            assert arg is not None
            data = arg.encode("utf-8")
            end = "true" if e.name == "endswith" else "false"
            return _T("bool", f"{self.p}_affix(&o, {t.c}, {c_string(data)}, {len(data)}, {end})")
        if e.name in ("upper", "lower", "capitalize", "title", "swapcase", "casefold"):
            # (as the filters, of a string; title Python's, P_ptitle)
            name = "ptitle" if e.name == "title" else e.name
            self.helpers |= {"mstr", name}
            return _T("str", f"{self.p}_{name}(&o, {self.p}_mstr(&o, {t.c}))", string=True)
        if e.name in ("removeprefix", "removesuffix"):
            self.helpers.add("rmfix")
            assert arg is not None
            data = arg.encode("utf-8")
            end = "true" if e.name == "removesuffix" else "false"
            return _T("str", f"{self.p}_rmfix(&o, {t.c}, {c_string(data)}, {len(data)}, {end})",
                      string=True)
        if e.name in ("find", "rfind", "index", "rindex"):
            self.helpers.add("sfind")
            assert arg is not None
            data = arg.encode("utf-8")
            last = "true" if e.name[0] == "r" else "false"
            must = "true" if e.name.endswith("index") else "false"
            return _T("int", f"{self.p}_sfind(&o, {t.c}, {c_string(data)}, {len(data)}, {last}, "
                             f"{must})")
        if e.name in ("isspace", "isalpha", "isdecimal", "isdigit", "isnumeric", "isalnum",
                      "isascii"):
            # (each code point in the class: P_cls_<name>, P_sall over its ranges)
            self.helpers |= {"sall", f"cls_{e.name}"}
            return _T("bool", f"{self.p}_cls_{e.name}(&o, {t.c})")
        if e.name in ("islower", "isupper", "istitle"):  # (P_scase: CPython's)
            self.helpers.add("scase")
            mode = {"islower": 1, "isupper": 2, "istitle": 0}[e.name]
            return _T("bool", f"{self.p}_scase(&o, {t.c}, {mode})")
        if e.name == "count":
            self.helpers.add("scount")
            assert arg is not None
            data = arg.encode("utf-8")
            return _T("int", f"{self.p}_scount(&o, {t.c}, {c_string(data)}, {len(data)})")
        self.helpers.add("strip")
        mode = {"lstrip": 1, "rstrip": 2, "strip": 3}[e.name]
        chars = "0, 0" if arg is None else f"{c_string(arg.encode())}, {len(arg)}"
        return _T("str", f"{self.p}_strip(&o, {t.c}, {chars}, {mode})")

    def _pad_method(self, e: ir.Method, t: _T) -> _T:
        """``s.ljust(width[, fillchar])`` (rjust, center; zfill(width)):
        Python's padding (P_pad), a width an int or a bool, a fillchar a
        constant code point (see string_method)."""
        kinds = self.values.get(e.args[0], TOP).kinds
        if kinds == {"bool"}:
            width = f"({self.truth(e.args[0])} ? 1L : 0L)"
        elif kinds == {"int"} and (n := self.expr(e.args[0])).kind == "int":
            width = n.c
        else:
            raise TemplateUnsupported(f"method {e.name} with a width not an int")
        fill = cast(str, cast(ir.Const, e.args[1]).value) if len(e.args) == 2 else (
            "0" if e.name == "zfill" else " ")
        data = fill.encode("utf-8")
        mode = {"ljust": 0, "rjust": 1, "center": 2, "zfill": 3}[e.name]
        self.helpers.add("pad")
        return _T("str", f"{self.p}_pad(&o, {t.c}, {width}, {c_string(data)}, {len(data)}, "
                         f"{mode})", string=True)

    def _etabs_method(self, e: ir.Method, t: _T) -> _T:
        """``s.expandtabs([tabsize])``: Python's (P_etabs), a tabsize an int
        or a bool (else Python's TypeError: see analyze), 8 if none given."""
        size = "8L"
        if e.args:
            kinds = self.values.get(e.args[0], TOP).kinds
            if kinds == {"bool"}:
                size = f"({self.truth(e.args[0])} ? 1L : 0L)"
            elif kinds == {"int"} and (n := self.expr(e.args[0])).kind == "int":
                size = n.c
            else:
                raise TemplateUnsupported("method expandtabs with a tabsize not an int")
        self.helpers.add("etabs")
        return _T("str", f"{self.p}_etabs(&o, {t.c}, {size})", string=True)

    def _replace_method(self, e: ir.Method, t: _T) -> _T:
        """``s.replace(old, new[, count])`` (see analyze): of strings (also
        of parts: joined; old, new also values of the tools: a string's
        kind is a string's), a count an int or a bool (a value of the
        tools: Python's int of it, see P_jint); of none, undefined (s, old,
        new; a value of the tools not a string) the render fails
        (P_mreplace)."""
        strs = [self.jexpr(x) for x in e.args[:2]]
        strs = [_T("str", self._joined(x)) if x.kind == "cat" else x for x in [t, *strs]]
        if any(x.kind not in ("str", "jv") for x in strs):
            raise TemplateUnsupported("method replace of "
                                      + "/".join(sorted({x.kind for x in strs} - {"str"})))
        count = "-1L"
        if len(e.args) == 3:
            kinds = self.values.get(e.args[2], TOP).kinds
            if kinds == {"bool"}:
                count = f"({self.truth(e.args[2])} ? 1L : 0L)"
            elif kinds == {"int"} and (n := self.expr(e.args[2])).kind == "int":
                count = n.c
            elif kinds and kinds <= {"int", "bool", "json", "none", "undefined"}:
                # (as a value, its kind at the render: none, undefined,
                # another value Python's TypeError)
                self.helpers.add("jint")
                count = f"{self.p}_jint(&o, {self._as_jv(self.jexpr(e.args[2]), 'count')})"
            else:
                raise TemplateUnsupported("method replace with a count not an int")
        self.helpers.add("mreplace")
        return _T("str", f"{self.p}_mreplace(&o, {strs[0].c}, {strs[1].c}, {strs[2].c}, "
                         f"{count})")

    # The tests of a selection (selectattr / rejectattr) of the messages:
    # their codes of sel_ok (None: the attribute's truth).
    SEL_TESTS = {None: 0, "equalto": 1, "eq": 1, "==": 1, "ne": 2, "!=": 2, "defined": 3,
                 "undefined": 4, "none": 5, "string": 6, "in": 7, "mapping": 11,
                 "iterable": 12, "sequence": 13, "number": 14, "boolean": 15, "integer": 16,
                 "float": 17, "true": 18, "false": 19}  # (11 on: P_jtest's what + 11)
    assert set(SEL_TESTS.values()) == {*range(8), *range(11, 20)}  # (see sel_ok)

    def _constant_v(self, value: str | int | bool | None) -> str:
        """The struct P_v of a constant of a selection's test: a string,
        none, an int's or a bool's JSON text (kind 3, see P_jeqc)."""
        p = self.p
        if isinstance(value, str):
            data = value.encode("utf-8")
            return f"(struct {p}_v){{{c_string(data)}, {len(data)}, 2}}"
        if value is None:
            return f"(struct {p}_v){{0, 0, 1}}"
        data = json.dumps(value).encode()
        return f"(struct {p}_v){{{c_string(data)}, {len(data)}, 3}}"

    def _constants(self, values: tuple) -> tuple[str, int]:
        """The C array (struct P_v; empty: a null pointer) of the constants
        *values* of the test in, their number."""
        p = self.p
        if not values:
            return f"(const struct {p}_v *)0", 0
        items = ", ".join(self._constant_v(x) for x in values)
        return f"(const struct {p}_v[]){{{items}}}", len(values)

    def _selection(self, e: ir.Filter) -> _T:
        """``msgs | selectattr(name, test, arg)`` (rejectattr alike, ``|
        list`` of it): kind "sel", the messages from c on and the arguments
        of sel_ok (*spec*); of a field of a string (or none, undefined)."""
        t = self.expr(e.operand)
        if e.name == "list":
            if e.args or e.kwargs or t.kind not in ("msgs", "sel"):
                raise TemplateUnsupported(f"filter list of {t.kind}")
            return _T(t.kind, t.c, spec=t.spec, listed=True, end=t.end, to=t.to)
        if t.kind != "msgs" and attr_test(e) and self.values.get(e, TOP).kinds == {"sel"} \
                and self.values[e].value == ():
            # (of a string's characters, none, undefined: known empty, see
            # analyze; no message from st->n on)
            return _T("sel", "st->n", spec=f"-1, 3, 0, {c_string(b'')}, 0, false")
        if t.kind != "msgs" or not attr_test(e):
            raise TemplateUnsupported(f"filter {e.name} of {t.kind}")
        if t.end is not None:
            raise TemplateUnsupported(f"filter {e.name} of a slice of the messages with an end")
        name, *test = test_values(e.args) or [None]
        assert isinstance(name, str)  # (see attr_test)
        if "." in name or name.isdigit() or name in runtime.JSON_FIELDS \
                or hasattr(dict, name) or "\0" in name:
            # (Jinja's attribute path; a JSON value's test not translated; a
            # dict's method, Jinja's of a message without the key; NUL)
            raise TemplateUnsupported(f"filter {e.name} of attribute {name}")
        test_name = test[0] if test else None
        assert test_name is None or isinstance(test_name, str)  # (see attr_test)
        code = self.SEL_TESTS[test_name]
        arg = test[1] if len(test) > 1 else 0
        f = self.fields.index(name) if name in self.fields else -1  # (-1: undefined)
        rej = 'true' if e.name == 'rejectattr' else 'false'
        if isinstance(arg, tuple):  # (in: the array of its constants, kind 3)
            items, n = self._constants(arg)
            return _T("sel", t.c, spec=f"{f}, {code}, 3, (const char *)(const void *){items}, "
                                       f"{n}, {rej}")
        ak, data = (1, b"") if arg is None else (2, arg.encode()) if isinstance(arg, str) \
            else (0, b"")  # (an int, a bool: equal to no field's value)
        return _T("sel", t.c, spec=f"{f}, {code}, {ak}, {c_string(data)}, {len(data)}, "
                                   f"{rej}")

    def _gen_source(self, e: ir.Filter, head: bool) -> _T:
        """Python's list of the operand of the generator *e* (see _viewed;
        a string of parts one); of *head* (its first item only, see _gen_head)
        not of a generator (all its items built: a later item's error)."""
        if head and self._generated_kind(e.operand):
            raise TemplateUnsupported("first of a generator of a generator")
        if self.values.get(e.operand, TOP).kinds == {"sel"}:
            g = self._sel_value(e.operand)
            if g is not None:
                return g
        t = self._viewed(e.operand)
        t = self._one(t)  # (a string of parts: one)
        return self._as_value(t)  # (the messages: the list of their dicts)

    def _sel_value(self, e: ir.Expr) -> _T | None:
        """A selection of the messages (*e* a selectattr, rejectattr of
        them, | list of one) as a value: the list of the dicts of the
        messages passing its test (see _selected of the messages' dicts);
        of another (a variable holding one) None (see _viewed: a listed
        one's items; Jinja's generator, its first use consumes it, not
        translated)."""
        while isinstance(e, ir.Filter) and e.name == "list" and not e.args and not e.kwargs:
            e = e.operand
        if not isinstance(e, ir.Filter) or select_attribute(e) is None:
            return None
        return self._selected(e)

    def _gen_head(self, t: _T, head: bool) -> str:
        """*t* (a generator's operand), of *head* its first item only (as
        Jinja's first: the generator iterated up to it; see P_jhead)."""
        if not head:
            return t.c
        self.helpers.add("jhead")
        return f"{self.p}_jhead(&o, {t.c})"

    def _mapped(self, e: ir.Filter, head: bool = False) -> _T:
        """``x | map(name) | list`` (*e* the map, see map_filter): the
        filter of (Python's str of; length, count: Jinja's length of) each
        item of Python's list of x (see P_jlist), in scratch
        (P_jmap_<name>)."""
        name = map_filter(e)
        t = self._gen_source(e, head)
        if name is None or t.kind not in ("jv", "str"):
            raise TemplateUnsupported(f"filter map of {t.kind}")
        self.helpers.add(f"jmap_{name}")
        return _T("jv", f"{self.p}_jmap_{name}(&o, {self._gen_head(t, head)})")

    def _unique(self, e: ir.Filter, head: bool = False) -> _T:
        """``x | unique(case_sensitive=c) | list`` (*e* the unique, see
        unique_case): the items of Python's list of x (see P_jlist) whose
        key no item before had, in scratch (P_junique)."""
        cs = unique_case(e)
        t = self._gen_source(e, head)
        if t.kind not in ("jv", "str"):
            raise TemplateUnsupported(f"filter unique of {t.kind}")
        self.helpers.add("junique")
        return _T("jv", f"{self.p}_junique(&o, {self._gen_head(t, head)}, "
                        f"{'true' if cs else 'false'})")

    def _batch(self, e: ir.Filter, head: bool = False) -> _T:
        """``x | batch(n, fill) | list`` (*e* the batch, see batch_args):
        lists of n items of Python's list of x (see P_jlist), the last
        filled up with fill (where given), in scratch (P_jbatch; slice: n
        lists, P_jcols); of *head* all of x (not a generator, see
        _gen_source: its items built)."""
        batch = batch_args(e)
        assert batch is not None
        n, fill = batch
        t = self._gen_source(e, head)
        if t.kind not in ("jv", "str"):
            raise TemplateUnsupported(f"filter {e.name} of {t.kind}")
        p = self.p
        f = f"(struct {p}_v){{0, 0, 0}}, false" if fill is None \
            else f"{self._item_value(fill, f'filter {e.name}')}, true"
        call = "jbatch" if e.name == "batch" else "jcols"
        self.helpers.add(call)
        return _T("jv", f"{p}_{call}(&o, {t.c}, {n}, {f})")

    def _mapped_attribute(self, e: ir.Filter, head: bool = False) -> _T:
        """``x | map(attribute=..., default=d) | list`` (*e* the map, see
        map_attribute): per item of Python's list of x (see P_jlist) Jinja's
        getitem of each part (see P_jattr, P_jidx), undefined: d (where
        given), in scratch (P_jmapattr)."""
        bound = map_attribute(e)
        assert bound is not None
        parts, default = bound
        t = self._gen_source(e, head)
        if t.kind not in ("jv", "str"):  # (a string: its characters; none: no items)
            raise TemplateUnsupported(f"filter map of {t.kind}")
        p = self.p
        d = f"(struct {p}_v){{0, 0, 0}}" if default is None \
            else self._as_jv(self._as_value(self.expr(default)), "default")
        self.helpers.add("jmapattr")
        return _T("jv", f"{p}_jmapattr(&o, {self._gen_head(t, head)}, {self._mparts(parts)}, "
                        f"{len(parts)}, {d}, "
                        f"{'true' if default is not None else 'false'})")

    def _selected(self, e: ir.Filter, head: bool = False) -> _T:
        """``x | selectattr(name, test, arg) | list`` (rejectattr alike; *e*
        the selectattr, see select_attribute) of a value: the items of
        Python's list of x (see P_jlist) whose attribute passes the test (as
        sel_ok's codes, see SEL_TESTS), in scratch (P_jselattr)."""
        parts = select_attribute(e)
        assert parts is not None
        t = self._gen_source(e, head)
        if t.kind not in ("jv", "str"):  # (a string: its characters; none: no items)
            raise TemplateUnsupported(f"filter {e.name} of {t.kind}")
        p = self.p
        rej = 'true' if e.name in ('rejectattr', 'reject') else 'false'
        lim = '(size_t)1' if head else '(size_t)-1'
        if (bound := runtime_test(e)) is not None:  # (its argument a value: see analyze)
            w = self._item_value(bound[1], f"argument of filter {e.name}")
            self.helpers.add("jselattr")
            return _T("jv", f"{p}_jselattr(&o, {t.c}, {self._mparts(parts)}, {len(parts)}, "
                            f"{RUNTIME_TESTS[bound[0]]}, {w}, {rej}, {lim})")
        if (mod := mod_test(e)) is not None:  # (its divisor: w's n, see P_jselattr)
            self.helpers.add("jselattr")
            return _T("jv", f"{p}_jselattr(&o, {t.c}, {self._mparts(parts)}, {len(parts)}, "
                            f"{MOD_TESTS[mod[0]]}, (struct {p}_v){{0, (size_t)({mod[1]}L), 0}}, "
                            f"{rej}, {lim})")
        test = test_values(e.args) or []
        if e.name in ("selectattr", "rejectattr"):  # (its first argument the attribute)
            test = test[1:]
        test_name = test[0] if test else None
        assert test_name is None or isinstance(test_name, str)  # (see attr_test)
        arg = test[1] if len(test) > 1 else None
        if isinstance(arg, tuple):  # (in: the list of its constants)
            items, n = self._constants(arg)
            w = f"(struct {p}_v){{(const char *)(const void *){items}, {n}, 4}}"
        else:
            w = self._constant_v(arg)
        self.helpers.add("jselattr")
        return _T("jv", f"{p}_jselattr(&o, {t.c}, {self._mparts(parts)}, {len(parts)}, "
                        f"{self.SEL_TESTS[test_name]}, {w}, {rej}, {lim})")

    def _mparts(self, parts: list[str | int]) -> str:
        """The C array of an attribute path's parts (struct P_mpart; none:
        a null pointer)."""
        p = self.p
        if not parts:
            return f"(const struct {p}_mpart *)0"
        specs = []
        for part in parts:
            if isinstance(part, int):
                specs.append(f"{{0, 0, {part}L, 0u}}")
            else:
                data = part.encode("utf-8")
                # (of a name starting with _ the member, else undefined: the
                # sandbox's attribute)
                codes = 0 if part.startswith("_") else _method_codes(part)
                specs.append(f"{{{c_string(data)}, {len(data)}, 0L, {codes}u}}")
        return f"(const struct {p}_mpart[]){{{', '.join(specs)}}}"

    def _sort(self, e: ir.Filter) -> _T:
        """``x | sort(reverse, case_sensitive, attribute)`` (see
        sort_options): Python's sorted of Python's list of x (see P_jlist)
        by the key, in scratch (P_jsort)."""
        options = sort_options(e)
        if options is None:
            raise TemplateUnsupported("filter sort of other arguments")
        rev, cs, parts = options
        t = self._viewed(e.operand)
        t = self._one(t)  # (a string of parts: one)
        if t.kind not in ("jv", "str"):
            raise TemplateUnsupported(f"filter sort of {t.kind}")
        self.helpers.add("jsort")
        flags = ", ".join("true" if x else "false" for x in (rev, cs))
        return _T("jv", f"{self.p}_jsort(&o, {t.c}, {flags}, {self._mparts(parts)}, "
                        f"{len(parts)})")

    def _groupby(self, e: ir.Filter) -> _T:
        """``x | groupby(attribute, case_sensitive=c)`` (see groupby_args; a
        for's iterable, see lower): Jinja's groups of Python's sorted of
        Python's list of x by the attribute, as lists (grouper, list), in
        scratch (P_jgroupby)."""
        options = groupby_args(e)
        if options is None:
            raise TemplateUnsupported("filter groupby of other arguments")
        parts, cs = options
        t = self._viewed(e.operand)
        t = self._one(t)  # (a string of parts: one)
        if t.kind not in ("jv", "str"):
            raise TemplateUnsupported(f"filter groupby of {t.kind}")
        self.helpers.add("jgroupby")
        return _T("jv", f"{self.p}_jgroupby(&o, {t.c}, {'true' if cs else 'false'}, "
                        f"{self._mparts(parts)}, {len(parts)})")

    def _sum(self, e: ir.Filter) -> _T:
        """``x | sum(attribute, start)`` (see analyze._sum): start an int, of
        a list literal, a list built at the render (a generator: its list),
        a value of the tools, a string: P_jsum (an int)."""
        options = sum_options(e)
        if options is None:
            raise TemplateUnsupported("filter sum of other arguments")
        parts, start = options
        sc = "0L"
        if start is not None:
            if self.values.get(start, TOP).kinds != {"int"}:
                raise TemplateUnsupported("filter sum with a start of another kind")
            sc = self.expr(start).c
        v = self.values.get(e.operand, TOP)
        if not isinstance(e.operand, ir.List) and not (
                v.kinds and v.kinds <= {"json", "str", "none", "undefined", "list", "slist"}):
            raise TemplateUnsupported(f"filter sum of {_jinja_type(e.operand)}")
        if v.md and parts:  # (of messages as values: their fields read not registered)
            raise TemplateUnsupported("filter sum of an attribute of a message as a value")
        # (a generator its list; | items as a value iterated not
        # translated, see _viewed)
        t = self._as_jv(self._viewed(e.operand, "filter sum"), "filter sum")
        self.helpers.add("jsum")
        return _T("int", f"{self.p}_jsum(&o, {t}, {sc}, {self._mparts(parts)}, {len(parts)})")

    def _generated_kind(self, e: ir.Expr) -> bool:
        """Whether *e* is a generator _generated translates as its list."""
        return isinstance(e, ir.Filter) and (
            map_filter(e) is not None or map_attribute(e) is not None
            or unique_case(e) is not None or batch_args(e) is not None
            or select_attribute(e) is not None and "list" in self.values.get(e, TOP).kinds)

    def _generated(self, e: ir.Expr, head: bool = False) -> _T | None:
        """Python's list of a generator *e* (map, unique, selectattr of a
        value: see _mapped, _mapped_attribute, _unique, _selected; of *head*
        of its first item at most, Jinja's iteration up to it), else
        None."""
        if not isinstance(e, ir.Filter) or not self._generated_kind(e):
            return None
        if map_filter(e) is not None:
            return self._mapped(e, head)
        if map_attribute(e) is not None:
            return self._mapped_attribute(e, head)
        if unique_case(e) is not None:
            return self._unique(e, head)
        if batch_args(e) is not None:
            return self._batch(e, head)
        return self._selected(e, head)

    def _min_max(self, e: ir.Filter) -> _T:
        """``[a, b, ...] | min`` (max): Python's min (max) of ints, the
        first of equal ones (P_imin, P_imax); of an empty list undefined
        (Jinja's); of a value of the tools, a list built at render time (a
        generator: its list), a string, a list literal of such values,
        strings, numbers, bools, none: P_jminmax (strings by
        their lower case unless case_sensitive; the key of each item its
        attribute).  Of other items, other operands, other arguments not
        translated."""
        options = minmax_options(e)
        if options is None:
            raise TemplateUnsupported(f"filter {e.name} of other arguments")
        cs, parts = options
        kinds = self.values.get(e, TOP).kinds
        if "json" in kinds and kinds <= {"json", "undefined"}:  # (of values: see P_jminmax)
            # (of a generator, a dict view its list: see _viewed)
            t = self._as_jv(self._viewed(e.operand, f"filter {e.name}"), f"filter {e.name}")
            self.helpers.add("jminmax")
            return _T("jv", f"{self.p}_jminmax(&o, {t}, {int(e.name == 'max')}, "
                            f"{'true' if cs else 'false'}, {self._mparts(parts)}, {len(parts)})")
        if parts:
            raise TemplateUnsupported(f"filter {e.name} of {_jinja_type(e.operand)}")
        if not isinstance(e.operand, ir.List):
            raise TemplateUnsupported(f"filter {e.name} of {_jinja_type(e.operand)}")
        if not e.operand.items:
            return self._undefined()
        items = [self.expr(x) for x in e.operand.items]
        for t in items:
            if t.kind != "int":
                raise TemplateUnsupported(f"filter {e.name} of {t.kind}")
        name = "imin" if e.name == "min" else "imax"
        self.helpers.add(name)
        c = items[0].c
        for t in items[1:]:
            c = f"{self.p}_{name}({c}, {t.c})"
        return _T("int", c)

    def _expr_Filter(self, e: ir.Filter) -> _T:
        if e.name == "length" and not e.args and not e.kwargs \
                and generator(e.operand):  # (Python's len of it: see analyze)
            self.helpers.add("fail")
            return _T("int", f"((void){self.p}_fail(&o), 0L)")
        if e.name == "list" and not e.args and not e.kwargs:
            t = self._generated(e.operand)
            if t is not None:
                return t
        if e.name == "list" and not e.args and not e.kwargs \
                and not self.values.get(e.operand, TOP).kinds <= {"sel", "msgs"}:
            t = self._viewed(e.operand)  # (a value: see P_jlist; a string one too)
            t = self._one(t)  # (a string of parts: one)
            if t.kind not in ("jv", "str"):
                raise TemplateUnsupported(f"filter list of {t.kind}")
            self.helpers.add("jlist")
            return _T("jv", f"{self.p}_jlist(&o, {t.c})")
        if e.name in ("min", "max"):
            return self._min_max(e)
        if e.name == "sort":
            return self._sort(e)
        if e.name == "groupby":
            return self._groupby(e)
        if e.name == "sum":
            return self._sum(e)
        if e.name in ("selectattr", "rejectattr", "list"):
            return self._selection(e)
        if e.name == "length" and not e.args and not e.kwargs:
            view = self._view(e.operand, "length")
            if view is not None:  # (of a dict view: its count)
                return view
            t = self.jexpr(e.operand)
            if t.kind == "jv":
                self.helpers.add("jlen")
                return _T("int", f"{self.p}_jlen(&o, {t.c})")
            t = self._narrow(t)
            t = self._one(t)  # (a + b of strings: one, in scratch)
            if t.kind == "msgs":
                return _T("int", f"(long)({self._end(t)} - {t.c})")
            if t.kind == "sel":
                self.helpers |= {"sel_ok", "sel_len"}
                return _T("int", f"(long){self.p}_sel_len(st, {t.c}, {t.spec})")
            # The count of a split's pieces (of rsplit too: as many
            # separators found right to left as left to right, the most
            # not overlapping).
            if t.kind == "strs" and t.part:  # (of partition, rpartition: three)
                self.helpers.add("npart")
                return _T("int", f"(long){self.p}_npart(&o, {t.c})")
            if t.kind == "strs" and t.keep is not None:  # (of splitlines)
                self.helpers.add("nlines")
                return _T("int", f"(long){self.p}_nlines(&o, {t.c})")
            if t.kind == "strs" and t.sep == b"":  # (of whitespace)
                self.helpers.add("nwsplit")
                return _T("int", f"(long){self.p}_nwsplit(&o, {t.c}, {t.msplit}L)")
            if t.kind == "strs":  # the count of a split's pieces
                self.helpers.add("nsplit")
                assert t.sep is not None
                return _T("int", f"(long){self.p}_nsplit(&o, {t.c}, {c_string(t.sep)}, "
                                 f"{len(t.sep)}, {t.msplit}L)")
            if t.kind == "str":  # its code points, as a for over it counts
                self.helpers.add("chars")
                return _T("int", f"(long){self.p}_chars(&o, {t.c})")
            raise TemplateUnsupported(f"filter length of {t.kind}")
        if e.name == "tojson" and json_options(e) is not None:
            t = self._copied(self.jexpr(e.operand))
            if t.kind in ("str", "cat"):  # (a string, none, undefined: as a value)
                t = _T("jv", self._as_jv(t, "filter tojson"))
            if t.kind == "jv":  # written to scratch
                indent, ascii_, sep, sort = self._json_opts(e)
                self.helpers.add("jdumps")
                return _T("str", f"{self.p}_jdumps(&o, {t.c}, {indent}L, "
                                 f"{'true' if ascii_ else 'false'}, {sep}, "
                                 f"{'true' if sort else 'false'})")
        if e.name == "tojson" and not e.args and set(e.kwargs) <= {"indent"}:
            t = self._copied(self.expr(e.operand))
            if t.kind == "str" and t.known == 1:
                return self._literal("null")
            if t.kind == "str" and t.known == 0:  # not serializable: Jinja's error
                self.helpers.add("s")
                return _T("str", f"{self.p}_s(&o, {t.c})")
            raise TemplateUnsupported(f"filter tojson of {t.kind}")
        if e.name == "urlencode" and not e.args and not e.kwargs:  # (see analyze, P_urlq)
            kinds = self.values.get(e.operand, TOP).kinds
            if not kinds <= {"str", "undefined", "none", "bool", "int", "float"}:
                # (of a list, a dict, a value: a query string of its items)
                raise TemplateUnsupported(f"filter urlencode of {'/'.join(sorted(kinds))}")
            t = self._one(self._string_filter(e.operand, "filter urlencode"))
            if t.kind != "str":
                raise TemplateUnsupported(f"filter urlencode of {_kind(t)}")
            self.helpers.add("urlq")
            return _T("str", f"{self.p}_urlq(&o, {t.c})", string=True)
        if (space := xmlattr_args(e)) is not None:  # (see analyze, P_jxmlattr)
            v = self._item_value(e.operand, "filter xmlattr")
            self.helpers.add("jxmlattr")
            return _T("str", f"{self.p}_jxmlattr(&o, {v}, {'true' if space else 'false'})",
                      string=True)
        if e.name in ("escape", "forceescape") and not e.args and not e.kwargs:
            # (see analyze: of a Markup escape's the Markup)
            if e.name == "escape" and markup_filter(e.operand):
                return self.expr(e.operand)
            t = self._one(self._string_filter(e.operand, f"filter {e.name}"))
            if t.kind != "str":
                raise TemplateUnsupported(f"filter {e.name} of {_kind(t)}")
            self.helpers.add("hesc")
            return _T("str", f"{self.p}_hesc(&o, {t.c})", string=True)
        if e.name in ("string", "safe") and not e.args and not e.kwargs:  # (safe: see analyze)
            return self._string_filter(e.operand, f"filter {e.name}")
        if e.name == "join" and len(e.args) <= 1 and not e.kwargs:
            t = self._viewed(e.operand)  # (of a string its characters: see P_join)
            t = self._one(t)  # (a string of parts: one)
            if t.kind not in ("jv", "str"):
                raise TemplateUnsupported(f"filter join of {_kind(t)}")
            sep = self._literal("") if not e.args else \
                self._string_filter(e.args[0], "separator of join")  # (a value: its str)
            sep = self._one(sep)  # (an int's decimal, a + b: one string)
            if sep.kind != "str":
                raise TemplateUnsupported(f"filter join with a separator of {sep.kind}")
            self.helpers.add("join")
            return _T("str", f"{self.p}_join(&o, {t.c}, {sep.c})")
        if e.name == "trim" and not e.args and not e.kwargs:
            if self.values.get(e.operand, TOP).kinds <= {"str", "none", "undefined"}:
                t = self._copied(self.expr(e.operand))
            else:  # (Python's str of it first, see do_trim)
                t = self._string_filter(e.operand, "filter trim")
            if t.kind == "cat":  # part by part (strip of the whole), no copy
                self.helpers.add("trimpart")
                arr = self._array(t)
                return _T("cat", "", parts=[_T("str", f"{self.p}_trimpart({arr}, {i})")
                                            for i in range(len(t.pieces()))])
            if t.kind != "str":
                raise TemplateUnsupported(f"filter trim of {t.kind}")
            self.helpers.add("trim")
            return _T("str", f"{self.p}_trim({t.c})")
        if e.name == "replace" and (bound := replace_args(e)) is not None:
            # (Python's str of each: see analyze)
            t, old, new = (self._string_filter(x, "filter replace")
                           for x in (e.operand, bound[0], bound[1]))
            strs = [_T("str", self._joined(x)) if x.kind == "cat" else x for x in (t, old, new)]
            if any(x.kind != "str" for x in strs):
                raise TemplateUnsupported("filter replace of "
                                          + "/".join(sorted({x.kind for x in strs} - {"str"})))
            kinds = TOP.kinds if bound[2] is None else self.values.get(bound[2], TOP).kinds
            if bound[2] is None or isinstance(bound[2], ir.Const) and bound[2].value is None:
                count = "-1L"
            elif kinds == {"bool"}:
                count = f"({self.truth(bound[2])} ? 1L : 0L)"
            elif kinds == {"int"} and (n := self.expr(bound[2])).kind == "int":
                count = n.c
            elif kinds and kinds <= {"int", "bool", "none"}:
                # (of mixed kinds, none too: as a value, its kind at the render)
                self.helpers.add("rcount")
                count = f"{self.p}_rcount(&o, {self._as_jv(self.jexpr(bound[2]), 'count')})"
            else:
                raise TemplateUnsupported("filter replace with a count not an int")
            self.helpers.add("replace")
            return _T("str", f"{self.p}_replace(&o, {strs[0].c}, {strs[1].c}, {strs[2].c}, "
                             f"{count})", string=True)
        if e.name == "indent":  # (see analyze.indent_args, P_indent)
            opts = indent_args([self.values.get(x, TOP) for x in e.args],
                               {k: self.values.get(x, TOP) for k, x in e.kwargs.items()})
            t = self._one(self.expr(e.operand)) if opts is not None else None
            if opts is not None and t is not None and t.kind == "str":
                text = opts[0].encode()
                ind = f"(struct {self.p}_v){{{c_string(text)}, {len(text)}, 2}}"
                self.helpers.add("indent")
                return _T("str", f"{self.p}_indent(&o, {t.c}, {ind}, "
                                 f"{'true' if opts[1] else 'false'}, "
                                 f"{'true' if opts[2] else 'false'})", string=True)
        if e.name == "wordcount" and not e.args and not e.kwargs:  # (see P_wcount)
            t = self._one(self._string_filter(e.operand, "filter wordcount"))
            if t.kind != "str":
                raise TemplateUnsupported(f"filter wordcount of {t.kind}")
            self.helpers.add("wcount")
            return _T("int", f"{self.p}_wcount(&o, {t.c})")
        if e.name in ("upper", "lower", "capitalize", "title") and not e.args \
                and not e.kwargs:
            t = self._string_filter(e.operand, f"filter {e.name}")  # (Python's str first)
            t = self._one(t)  # (a string of parts: one, in scratch)
            if t.kind != "str":
                raise TemplateUnsupported(f"filter {e.name} of {t.kind}")
            self.helpers.add(e.name)
            return _T("str", f"{self.p}_{e.name}(&o, {t.c})", string=True)
        if e.name == "int" and self.values.get(e, TOP).kinds == {"int"}:
            # (of a known value: folded; its arguments known, fit do_int's)
            kinds = self.values.get(e.operand, TOP).kinds
            if kinds == {"int"}:
                return self.expr(e.operand)
            if kinds == {"bool"}:
                return _T("int", f"({self.truth(e.operand)} ? 1L : 0L)")
            t = self.jexpr(e.operand) if "json" in kinds else self.expr(e.operand)
            t = self._one(t)  # (a string of parts: one, in scratch)
            if t.kind in ("int", "iu", "bool") and "json" in kinds:  # (as a value)
                t = _T("jv", self._as_jv(t, "filter int"))
            # (the default: a constant int, see analyze._int)
            given = dict(zip(("default", "base"), e.args)) | e.kwargs
            d = self.values.get(given["default"], TOP).value if "default" in given else 0
            if type(d) is not int or abs(d) > 2**31 - 1:
                raise TemplateUnsupported("filter int of a default not a constant of 32 bits")
            if t.kind == "str" and set(given) <= {"default"}:  # (or none)
                self.helpers.add("toint")
                return _T("int", f"{self.p}_toint(&o, {t.c}, {d}L)")
            if t.kind == "jv" and set(given) <= {"default"}:  # (see P_jtoint)
                self.helpers |= {"toint", "jtoint"}  # (P_toint before: see runtime)
                return _T("int", f"{self.p}_jtoint(&o, {t.c}, {d}L)")
        if e.name == "float" and len(e.args) + len(e.kwargs) <= 1 and set(e.kwargs) <= {"default"} \
                and "json" in self.values.get(e.operand, TOP).kinds:  # (see P_jfloat)
            given = e.args[0] if e.args else e.kwargs.get("default")
            dval = self.values.get(given, TOP) if given is not None else None
            if dval is None or float_default(dval):
                d = dval.value if dval is not None else 0.0
                t = self.jexpr(e.operand)
                text = repr(d)  # (Python's: a JSON number)
                dv = f"(struct {self.p}_v){{{c_string(text.encode())}, {len(text)}, 3}}"
                self.helpers.add("jfloat")
                return _T("jv", f"{self.p}_jfloat(&o, {self._as_jv(t, 'filter float')}, {dv})")
        if e.name == "round" and len(e.args) <= 2 and set(e.kwargs) <= {"precision", "method"}:
            # Python's round (see analyze._round): its arguments known.
            given = dict(zip(("precision", "method"), e.args)) | e.kwargs
            opts = {k: self.values.get(x, TOP) for k, x in given.items()}
            precision = opts["precision"].value if "precision" in opts else 0
            method = opts["method"].value if "method" in opts else "common"
            kinds = self.values.get(e.operand, TOP).kinds
            if all(x.exact() and not x.err for x in opts.values()) and method == "common" \
                    and isinstance(precision, int) and precision >= 0:
                if kinds == {"int"}:
                    return self.expr(e.operand)
                if kinds == {"bool"}:
                    return _T("int", f"({self.truth(e.operand)} ? 1L : 0L)")
                if "json" in kinds:
                    t = self._as_jv(self.jexpr(e.operand), "filter round")
                    self.helpers.add("jround")  # (beyond 1000 digits: none to round)
                    return _T("jv", f"{self.p}_jround(&o, {t}, {min(int(precision), 1000)}L)")
        if e.name == "abs" and not e.args and not e.kwargs:  # (Python's abs: see P_jabs)
            kinds = self.values.get(e.operand, TOP).kinds
            if kinds == {"int"}:
                self.helpers.add("iabs")
                return _T("int", f"{self.p}_iabs({self.expr(e.operand).c})")
            if kinds == {"bool"}:
                return _T("int", f"({self.truth(e.operand)} ? 1L : 0L)")
            if "json" in kinds:
                t = self.jexpr(e.operand)
                self.helpers.add("jabs")
                return _T("jv", f"{self.p}_jabs(&o, {self._as_jv(t, 'filter abs')})")
        if e.name == "items" and not e.args and not e.kwargs:
            # Jinja's items filter as a value (a for's: see _for): a
            # generator, of any operand (no mapping fails when iterated),
            # see P_jgen.
            t = self._as_jv(self.jexpr(e.operand), "filter items")
            self.helpers.add("jgen")
            return _T("jv", f"{self.p}_jgen({t})")
        raise TemplateUnsupported(f"filter {e.name}")

    def truth(self, e: ir.Expr) -> str:
        """C condition: *e*'s value is true in Jinja."""
        if self.values.get(e, TOP).fails():  # (Jinja's error where evaluated: see analyze)
            self.helpers.add("fail")
            return f"((void){self.p}_fail(&o), false)"
        cond = self._split(e)
        if cond is not None:  # per branch
            a, b = self.truth(cond.then), self.truth(cond.else_)
            return f"({self.truth(cond.test)} ? {a} : {b})"
        if isinstance(e, (ir.And, ir.Or)):  # of its operands' (b evaluated where Jinja does)
            op = "&&" if isinstance(e, ir.And) else "||"
            return f"({self.truth(e.left)} {op} {self.truth(e.right)})"
        if generator(e):
            return self._generator_truth(e)
        t = self.jexpr(e)
        if t.kind == "jv":
            self.helpers.add("jtrue")
            return f"{self.p}_jtrue({t.c})"
        if t.kind in ("bool", "cond"):
            return t.c
        if t.kind == "int":
            return f"({t.c} != 0)"
        if t.kind == "iu":  # (undefined: false)
            self.helpers.add("iu_true")
            return f"{self.p}_iu_true({t.c})"
        if t.kind == "str" and t.known is not None:  # undefined, none: false
            return "false"
        if t.kind == "str":
            self.helpers.add("true")
            return f"{self.p}_true({t.c})"
        if t.kind == "cat":  # a string: one part not empty (each part evaluated)
            self.helpers.add("true_cat")
            return f"{self.p}_true_cat({self._array(t)})"
        if t.kind in ("acc", "segs"):  # a string: one part not empty
            self.helpers.add("true_acc")
            return f"{self.p}_true_acc(st, {self._segments(t)})"
        if t.kind == "msgs":
            return f"({self._end(t)} > {t.c})"
        if t.kind == "sel":  # (a generator: true)
            self.helpers |= {"sel_ok", "sel_len"}
            return f"({self.p}_sel_len(st, {t.c}, {t.spec}) > 0)" if t.listed else "true"
        if t.kind in ("msg", "msgn"):  # a dict, not empty; undefined, none out of range
            return f"({t.c} < st->n)"
        raise TemplateUnsupported(f"truth value of {t.kind}")

    def _generator_truth(self, e: ir.Expr) -> str:
        """C condition, true: the truth of Jinja's generator *e* (see
        generator; not iterated), its operand and arguments evaluated
        where they may fail (their error the render's)."""
        assert isinstance(e, ir.Filter)
        parts = []
        for x in (e.operand, *e.args, *e.kwargs.values()):
            if not self.values.get(x, TOP).err:
                continue
            if generator(x):
                parts.append(f"(void){self._generator_truth(x)}")
                continue
            t = self._one(self.jexpr(x))  # (a string of parts: one)
            if t.kind == "msgs":  # (its bounds)
                parts.append(f"(void)({t.c}), (void)({self._end(t)})")
                continue
            if t.kind not in ("jv", "str", "int", "iu", "bool", "msg", "msgn"):
                raise TemplateUnsupported(f"truth value of filter {e.name} of {t.kind}")
            parts.append(f"(void)({t.c})")
        return f"({', '.join([*parts, 'true'])})"

    # Truth values known when translating are folded before (.fold).
    def _expr_Not(self, e: ir.Not) -> _T:
        return _T("bool", f"!{self.truth(e.operand)}")

    # Jinja's `and` / `or` give an operand, not a bool.  Of operands of
    # one kind (str, int, bool) that value; else kind "cond", only its truth
    # value known (a condition, not a value to print or compare).
    def _expr_And(self, e: ir.And) -> _T:
        return self._and_or(e, "&&")

    def _expr_Or(self, e: ir.Or) -> _T:
        return self._and_or(e, "||")

    def _and_or(self, e: ir.And | ir.Or, op: str) -> _T:
        """``a and b`` (*op* ``&&``) / ``a or b`` (``||``): of two bools
        C's *op*; of two strings or ints, of values (of the tools, lists,
        dicts; with strings, messages: a value) the operand Jinja's gives,
        ``a`` evaluated again for it (an expression's translation is pure
        but for the error flag, set alike each time)."""
        if self.values.get(e.right, TOP).fails() and not self.values.get(e.left, TOP).fails():
            # Of a right operand that always fails (Jinja's error, see
            # analyze): taken where Jinja evaluates it, else the left.
            if self._one(self.jexpr(e.left)).kind in ("str", "int", "iu", "bool", "jv"):
                return self._cond_failing(self.truth(e.left), e.left, op == "&&")
            # (else only its truth value: that of both, see below)
            return _T("cond", f"({self.truth(e.left)} {op} {self.truth(e.right)})")
        operands: list[ir.Expr] = []  # of a chain ``a or b or c`` (left nested), flat:
        while isinstance(e.left, type(e)) and not self.values.get(e.left.right, TOP).fails():
            # (each operand once per link in C; a link of a failing one: see above)
            operands.append(e.right)
            e = e.left
        operands += [e.right, e.left]
        operands.reverse()
        truths = [self.truth(o) for o in operands]
        jvalues = [self.jexpr(o) for o in operands]
        jkinds = {v.kind for v in jvalues}
        if "jv" in jkinds and "msg" in jkinds:  # a message as a value
            jvalues = [self._as_value(v) for v in jvalues]
            jkinds = {v.kind for v in jvalues}
        if "jv" in jkinds and jkinds <= {"jv", "str"}:  # values (a string one too): one
            c = jvalues[-1].c
            for t, v in zip(reversed(truths[:-1]), reversed(jvalues[:-1])):
                c = f"({t} ? {c} : {v.c})" if op == "&&" else f"({t} ? {v.c} : {c})"
            return _T("jv", c)
        values = [self.expr(o) for o in operands]
        if "jv" in jkinds and jkinds <= _VALUE_KINDS:  # with an int, a bool, ...: a value
            values = jvalues
        kinds = {v.kind for v in values}
        if kinds == {"bool"}:
            return _T("bool", f"({f' {op} '.join(truths)})")
        if len(kinds) == 1 and kinds <= {"str", "int"} or kinds <= {"int", "iu"}:
            c = values[-1].c  # the last operand if all others pass on
            for t, v in zip(reversed(truths[:-1]), reversed(values[:-1])):
                c = f"({t} ? {c} : {v.c})" if op == "&&" else f"({t} ? {v.c} : {c})"
            return _T("iu" if "iu" in kinds else values[0].kind, c)
        if len(kinds) > 1 and kinds <= _VALUE_KINDS:
            # Of different kinds: the operand Jinja gives as a value.
            c = self._as_jv(values[-1], "operand")
            for t, v in zip(reversed(truths[:-1]), reversed(values[:-1])):
                c = f"({t} ? {c} : {self._as_jv(v, 'operand')})" if op == "&&" \
                    else f"({t} ? {self._as_jv(v, 'operand')} : {c})"
            return _T("jv", c)
        return _T("cond", f"({f' {op} '.join(truths)})")

    def _expr_Let(self, e: ir.Let) -> _T:
        """*e*'s body with its temporary: C's ``(t = value, body)`` (the
        value evaluated once, where Jinja does)."""
        t = self.jexpr(e.value)
        if t.kind == "cat" and e.joined:  # (its reads each a join: joined once)
            t = self._one(t)
        v = f"struct {self.p}_v"
        ctypes = {"str": (v, "{0, 0, 0}"), "jv": (v, "{0, 0, 0}"), "bool": ("bool", "false"),
                  "int": ("long", "0"), "iu": ("long", "0"), "msg": ("size_t", "0")}
        if t.kind not in ctypes and self.values.get(e.value, TOP).err:
            # (evaluated per read its error only where read: Jinja's is
            # where the temporary is set; a string of parts joined there, a
            # growing string's copied)
            if t.kind not in ("cat", "acc", "segs"):
                raise TemplateUnsupported(f"a temporary of {_kind(t)} that may fail")
            t = self._one(t)
        stored = t.kind in ctypes  # (else, a string of parts: evaluated per read)
        c = f"v{len(self.decls)}"
        decl = f"{ctypes[t.kind][0]} {c} = {ctypes[t.kind][1]};" if stored else ""
        if stored:
            self.decls.append(decl)
        old = self.vars.get(e.sym)
        self.vars[e.sym] = _T(t.kind, c) if stored else t  # (per translation: of a macro per call)
        try:
            body = self.jexpr(e.body)
        finally:
            if old is None:
                del self.vars[e.sym]
            else:
                self.vars[e.sym] = old
        if stored and body.kind == "cat":  # (a string of parts: joined, one C value)
            body = _T("str", self._joined(body))
        if stored and (body.kind not in ("str", "jv", "bool", "int", "iu", "cond")
                       or body.parts or body.segs):
            raise TemplateUnsupported(f"index of {_kind(body)}")
        if stored and not re.search(rf"\b{c}\b", body.c):  # (no read left: no temporary)
            self.decls[self.decls.index(decl)] = ""  # (its name kept: see _decls)
            return _T(body.kind, f"((void)({t.c}), {body.c})")
        return _T(body.kind, f"({c} = {t.c}, {body.c})") if stored else body

    def _expr_CondExpr(self, e: ir.CondExpr) -> _T:
        """``a if c else b``: C's ``c ? a : b`` (only the branch taken is
        evaluated, as in Jinja), of two strings, ints or bools, or of two
        slices of the messages (the index of the first message taken)."""
        c = self.truth(e.test)
        failing = [self.values.get(x, TOP).fails() for x in (e.then, e.else_)]
        if any(failing) and not all(failing):
            return self._cond_failing(c, e.else_ if failing[0] else e.then, failing[0])
        a, b = self.jexpr(e.then), self.jexpr(e.else_)
        if "jv" in (a.kind, b.kind) and "msg" in (a.kind, b.kind):  # a message as a value
            a, b = self._as_value(a), self._as_value(b)
        if "jv" in (a.kind, b.kind) and {a.kind, b.kind} <= {"jv", "str"}:
            # A value (a string one too; where a string is taken: see expr)
            return _T("jv", f"({c} ? {a.c} : {b.c})")
        if "jv" in (a.kind, b.kind) and {a.kind, b.kind} <= _VALUE_KINDS:
            # A value of the tools and an int, a bool, ...: a value (not one
            # where a string is taken).
            return _T("jv", f"({c} ? {self._as_jv(a, 'branch')} : {self._as_jv(b, 'branch')})")
        a, b = self._narrow(a), self._narrow(b)
        if {a.kind, b.kind} & {"acc", "segs"}:
            if self._split(e):  # (its users split it: see _split)
                raise TemplateUnsupported(f"conditional of {_kind(a)} and {_kind(b)}")
            return self._cond_segs(e, checked=False)
        if {a.kind, b.kind} <= {"str", "cat"} and "cat" in (a.kind, b.kind):
            # Part by part (the shorter one padded with empty strings; the
            # test evaluated per part: no side effect but the error flag).
            pa, pb = (t.pieces() for t in (a, b))
            empty = _T("str", f"(struct {self.p}_v){{\"\", 0, 2}}")
            n = max(len(pa), len(pb))
            pa, pb = pa + [empty] * (n - len(pa)), pb + [empty] * (n - len(pb))
            return _T("cat", "", parts=[_T("str", f"({c} ? {x.c} : {y.c})")
                                        for x, y in zip(pa, pb)])
        if a.kind in ("int", "iu") and _undefined_or_int(b) \
                or b.kind in ("int", "iu") and _undefined_or_int(a):
            if a.kind == b.kind == "int":
                return _T("int", f"({c} ? {a.c} : {b.c})")
            ca, cb = (_UNDEF_INT if x.kind == "str" else x.c for x in (a, b))
            return _T("iu", f"({c} ? {ca} : {cb})")
        ma, mb = self._msgn(a), self._msgn(b)
        if ma is not None and mb is not None and {a.kind, b.kind} & {"msg", "msgn"}:
            # A message (or none) and a message or none: the index (none's
            # _NONE_MSG); of messages only a message.
            kind = "msg" if a.kind == b.kind == "msg" else "msgn"
            return _T(kind, f"({c} ? {ma} : {mb})")
        if a.kind != b.kind and {a.kind, b.kind} <= _VALUE_KINDS:
            # Of different kinds: the branch taken as a value.
            return _T("jv", f"({c} ? {self._as_jv(a, 'branch')} : {self._as_jv(b, 'branch')})")
        if a.kind != b.kind or a.kind not in ("str", "int", "bool", "msgs"):
            raise TemplateUnsupported(f"conditional of {_kind(a)} and {_kind(b)}")
        if a.end != b.end:  # (its test evaluated once: of one end)
            raise TemplateUnsupported("conditional of slices of the messages with an end")
        return _T(a.kind, f"({c} ? {a.c} : {b.c})", end=a.end, to=a.to)  # (msgs: the index of its
        # first)

    def _cond_failing(self, c: str, other: ir.Expr, then_fails: bool) -> _T:
        """``a if c else b`` of a branch that always fails (Jinja's error,
        see analyze): the other branch's value, where the failing one is
        taken the error flag (and a placeholder of the other's kind)."""
        t = self._one(self.jexpr(other))  # (a + b of strings, a growing one: one string)
        zero = {"str": f"(struct {self.p}_v){{\"\", 0, 2}}", "int": "0L", "iu": "0L",
                "bool": "false"}.get(t.kind)
        if zero is None and t.kind != "jv":  # (a message, the messages: an index)
            raise TemplateUnsupported(f"conditional of {_kind(t)} and a failing branch")
        self.helpers.add("fail")
        failed = f"{self.p}_fail(&o)" if zero is None else f"((void){self.p}_fail(&o), {zero})"
        if then_fails:
            return _T(t.kind, f"({c} ? {failed} : {t.c})")
        return _T(t.kind, f"({c} ? {t.c} : {failed})")

    def _split(self, e: ir.Expr) -> ir.CondExpr | None:
        """*e* if a conditional of a growing string and a value maybe not a
        string (none, undefined, ...): no value of segments (see
        _cond_segs); its use is translated per branch instead (a case
        split: the test, then the use of the branch taken)."""
        if not isinstance(e, ir.CondExpr) \
                or any(self.values.get(x, TOP).fails() for x in (e.then, e.else_)):
            return None  # (of a failing branch: see _cond_failing)
        typed = ((e.then, self.expr(e.then)), (e.else_, self.expr(e.else_)))
        if not any(t.kind in ("acc", "segs") for _, t in typed):
            return None
        strings = all(t.kind in ("acc", "segs") or t.kind in ("str", "cat")
                      and self.values.get(x, TOP).kinds == {"str"} for x, t in typed)
        return None if strings else e

    def _cond_segs(self, e: ir.CondExpr, checked: bool) -> _T:
        """``a if c else b`` with a growing string as a branch: the segments
        of both branches, each one empty where its branch is not taken
        (only the branch taken evaluated; the test per segment: no side
        effect but the error flag).  *checked*: an operand of ``+``, a
        branch not a string Jinja's error (the error flag)."""
        c = self.truth(e.test)
        self.helpers.add("seg")
        seg = f"struct {self.p}_seg"
        empty = f"({seg}){{0, 0, 0, 0}}"
        segs = []
        for x, taken in ((e.then, True), (e.else_, False)):
            t = self.expr(x)
            if checked and t.kind not in ("acc", "segs"):
                t = _T("cat", "", parts=self._string_parts([t]))
            for s in self._seg_list(t):
                pair = (f"({seg}){s}", empty) if taken else (empty, f"({seg}){s}")
                segs.append(f"({c} ? {pair[0]} : {pair[1]})")
        return _T("segs", "", segs=segs)

    def _jeqc(self, v: _T, const: object, op: str) -> _T:
        """``v == const`` (``!=``: *op* ne) of a value of the tools *v* and an
        int, a bool, a finite float constant: Python's == of numbers (see
        _num_text, P_jeqc)."""
        text = _num_text(const)
        assert text is not None
        data = text.encode()
        self.helpers.add("jeqc")
        c = f"{self.p}_jeqc({v.c}, {c_string(data)}, {len(data)})"
        return _T("bool", c if op == "eq" else f"!{c}")

    def _float_eq(self, other: ir.Expr, kinds: frozenset[str] | set[str], value: float,
                  op: str) -> _T:
        """``other == value`` (``!=``: *op* ne) of a finite float constant and
        an operand of no value of the tools (its *kinds*): an int, a bool by
        value (Python's 1 == 1.0: of an integral one the int's comparison, one
        beyond every int never equal; of different kinds see P_jeqc); a
        string, a message, the messages, none, undefined never equal, the
        operand still evaluated (it may fail); another refused before it is
        translated."""
        if not kinds or not kinds <= _FLOAT_NEVER | {"int", "bool"}:
            raise TemplateUnsupported("float known only at the render")
        if "int" in kinds and "bool" not in kinds and float(value).is_integer() \
                and abs(value) <= _LONG_MAX:  # (beyond: no int, see _LONG_MAX)
            return self._expr_Compare(ir.Compare(other, [(op, ir.Const(int(value)))]))
        t = self.jexpr(other)
        if t.kind == "jv":  # (operands of different kinds: by value, see P_jeqc)
            return self._jeqc(t, value, op)
        if t.kind == "bool" and value in (0.0, 1.0):  # (Python's True == 1.0)
            return _T("bool", f"(({t.c}) {'==' if op == 'eq' else '!='} {int(value)})")
        if t.kind in ("str", "cat"):  # (every part evaluated)
            c = self._literal_array(t) if t.kind == "cat" else t.c
            return _T("bool", f"((void)({c}), {'false' if op == 'eq' else 'true'})")
        if t.kind == "msgn":  # a message or none: its index evaluated, never equal
            self.helpers.add("cmp")
            return _T("bool", f"({self.p}_cmp((long)({t.c}), 0L) {'==' if op == 'eq' else '!='} 2)")
        if t.kind not in ("int", "iu", "bool", "msgs", "msg", "strs", "segs"):
            raise TemplateUnsupported(f"comparison {op} of {t.kind} and a float")
        return self._known(t, op != "eq")

    def _float_order(self, other: ir.Expr, value: float, op: str) -> _T:
        """``other <op> value`` (*op* lt, lteq, gt, gteq) of a finite float
        constant: Python's ordering by value.  Of a value of the tools by its
        JSON text (see P_jcmpc; not a number: Python's error); of an int, a
        bool (maybe undefined: Python's error where undefined; only
        undefined refused, as against an int) the int comparison it equals: x < c
        as x < ceil(c), x <= c as x <= floor(c), x > c as x > floor(c), x >= c
        as x >= ceil(c) (beyond every int: always true or false, x still
        evaluated); another operand refused before it is translated."""
        kinds = self.values.get(other, TOP).kinds
        if "json" in kinds:
            v = self.jexpr(other)
            if v.kind != "jv":
                raise TemplateUnsupported("float known only at the render")
            data = cast(str, _num_text(value)).encode()
            self.helpers.add("jcmpc")
            c = f"{self.p}_jcmpc(&o, {v.c}, {c_string(data)}, {len(data)})"
            return _T("bool", f"({c} {_ORDERS[op]} 0)")
        if not kinds & {"int", "bool"} or not kinds <= {"int", "bool", "undefined"}:
            raise TemplateUnsupported("float known only at the render")
        k = math.ceil(value) if op in ("lt", "gteq") else math.floor(value)
        if k > _LONG_MAX:  # (every int below it)
            op, k = ("lteq" if op in ("lt", "lteq") else "gt"), _LONG_MAX
        elif k < -_LONG_MAX:  # (every int above it)
            op, k = ("lt" if op in ("lt", "lteq") else "gteq"), -_LONG_MAX
        return self._expr_Compare(ir.Compare(other, [(op, ir.Const(k))]))

    def _order_values(self, a: _T, b: _T, op: str) -> _T:
        """Python's ordering *op* of two values (strings, of the tools):
        see P_jcmpv."""
        self.helpers.add("jcmpv")
        x, y = (self._as_jv(t, f"comparison {op}") for t in (a, b))
        return _T("bool", f"({self.p}_jcmpv(&o, {x}, {y}) {_ORDERS[op]} 0)")

    def _expr_Compare(self, e: ir.Compare) -> _T:
        if len(e.ops) != 1:
            raise TemplateUnsupported("chained comparison")
        op, right = e.ops[0]
        for cond in (self._split(e.left), self._split(right)):
            if cond is not None:  # per branch
                per = [ir.Compare(x, [(op, right)]) if cond is e.left
                       else ir.Compare(e.left, [(op, x)]) for x in (cond.then, cond.else_)]
                a, b = (self.truth(x) for x in per)
                return _T("bool", f"({self.truth(cond.test)} ? {a} : {b})")
        for mod, const in ((e.left, right), (right, e.left)):
            if op in ("eq", "ne") and isinstance(mod, ir.BinOp) and mod.op == "mod" \
                    and isinstance(const, ir.Const) and isinstance(const.value, int) \
                    and abs(const.value) < 2**31 \
                    and "json" in self.values.get(mod.left, TOP).kinds:  # (a bool an int)
                return self._mod_eq(mod, int(const.value), op)
        if op in ("eq", "ne"):
            for const, other in ((right, e.left), (e.left, right)):
                if isinstance(const, ir.Const) and type(const.value) is float \
                        and _num_text(const.value) is not None:
                    # A float constant (no value of its own: see _expr_Const)
                    # and a value of the tools: by its value, see P_jeqc;
                    # another operand refused before it is translated.
                    kinds = self.values.get(other, TOP).kinds
                    if "json" not in kinds:
                        return self._float_eq(other, kinds, const.value, op)
                    v = self.jexpr(other)
                    if v.kind != "jv":
                        raise TemplateUnsupported("float known only at the render")
                    return self._jeqc(v, const.value, op)
        if op in ("lt", "lteq", "gt", "gteq"):
            for const, other in ((right, e.left), (e.left, right)):
                if isinstance(const, ir.Const) and type(const.value) is float \
                        and _num_text(const.value) is not None:
                    flip = {"lt": "gt", "lteq": "gteq", "gt": "lt", "gteq": "lteq"}
                    return self._float_order(other, const.value,
                                             op if const is right else flip[op])
        if op in ("in", "notin") and isinstance(e.left, ir.Const) \
                and type(e.left.value) is float and _num_text(e.left.value) is not None:
            # A float constant in a value (of the tools, a list built at the
            # render): its JSON text an item equal by value (see P_jhasv,
            # P_jeq); in the messages, a message (its keys), a split's
            # pieces: never; else refused before the operand is translated.
            kinds = self.values.get(right, TOP).kinds
            v = self._viewed(right, "in") if kinds & {"json", "list", "slist"} else None
            if v is None and kinds and kinds <= {"msgs", "msg", "strs", "undefined"}:
                t = self.jexpr(right)
                if t.kind in ("msgs", "msg", "strs"):
                    c = self._never(t, "comparison in")
                    return _T("bool", c if op == "in" else f"!{c}")
            if v is None or v.kind != "jv":
                raise TemplateUnsupported("float known only at the render")
            text = _num_text(e.left.value)
            assert text is not None
            data = text.encode()
            self.helpers.add("jhasv")
            c = (f"{self.p}_jhasv(&o, (struct {self.p}_v){{{c_string(data)}, {len(data)}, 3}}, "
                 f"{v.c})")
            return _T("bool", c if op == "in" else f"!{c}")
        a = self.jexpr(e.left)
        b = self._viewed(right, "in") if op in ("in", "notin") else self.jexpr(right)
        if "jv" in (a.kind, b.kind) and {a.kind, b.kind} & {"msg", "msgs"} \
                and (b if a.kind == "jv" else a).end is None:
            return self._jmcmp(a, b, op)  # (a slice with an end: the path below)
        if op in ("eq", "ne") and "strs" in (a.kind, b.kind):
            c = self._split_eq(a, b)
            return _T("bool", c if op == "eq" else f"!{c}")
        if op in ("in", "notin") and a.kind == "jv" and b.kind == "str" and b.known == 0:
            c = f"((void)({a.c}), false)"  # (undefined: no items)
            return _T("bool", c if op == "in" else f"!{c}")
        if "jv" in (a.kind, b.kind):
            if op in ("eq", "ne") and "cat" in (a.kind, b.kind) \
                    and {a.kind, b.kind} <= {"jv", "cat"}:
                c = self._jcat(a if a.kind == "cat" else b, b if a.kind == "cat" else a, False)
                return _T("bool", c if op == "eq" else f"!{c}")
            if op in ("eq", "ne") and {a.kind, b.kind} <= {"jv", "str"}:
                self.helpers.add("jeq")
                c = f"{self.p}_jeq(&o, {a.c}, {b.c})"
                return _T("bool", c if op == "eq" else f"!{c}")
            if op in ("in", "notin") and b.kind == "jv" and isinstance(e.left, ir.Const) \
                    and isinstance(e.left.value, str):
                data = e.left.value.encode("utf-8")
                self.helpers.add("jhas")
                c = f"{self.p}_jhas(&o, {b.c}, {c_string(data)}, {len(data)})"
                return _T("bool", c if op == "in" else f"!{c}")
            if op in ("in", "notin") and b.kind == "jv" and a.kind == "cat":
                c = self._jcat(a, b, True)
                return _T("bool", c if op == "in" else f"!{c}")
            if op in ("in", "notin") and b.kind == "jv" and a.kind in ("jv", "str", "int", "iu",
                                                                       "bool"):
                # (an int, a bool: its JSON value, equal by value, see P_jeq)
                if a.kind == "int" and not re.fullmatch(r"-?\d+L", a.c):  # (in no scratch)
                    self.helpers.add("jhasi")
                    c = f"{self.p}_jhasi(&o, {a.c}, {b.c})"
                    return _T("bool", c if op == "in" else f"!{c}")
                self.helpers.add("jhasv")
                c = f"{self.p}_jhasv(&o, {self._as_jv(a, 'comparison in')}, {b.c})"
                return _T("bool", c if op == "in" else f"!{c}")
            if op in _ORDERS and {a.kind, b.kind} <= {"jv", "str", "cat"}:
                return self._order_values(a, b, op)
            if op in _ORDERS and {a.kind, b.kind} <= {"jv", "int", "iu"} and a.kind != b.kind:
                # (Python's: of a number, a bool by value; see P_jcmpi)
                v, x = (a, self._int(b, right)) if a.kind == "jv" else (b, self._int(a, e.left))
                self.helpers.add("jcmpi")
                c = f"{self.p}_jcmpi(&o, {v.c}, {x.c})"
                return _T("bool", f"({c} {_ORDERS[op]} 0)" if a.kind == "jv"
                          else f"(0 {_ORDERS[op]} {c})")
            const = e.left if b.kind == "jv" else right
            if op in ("eq", "ne") and isinstance(const, ir.Const) \
                    and type(const.value) in (int, bool):  # by its value
                return self._jeqc(b if b.kind == "jv" else a, const.value, op)
            if op in ("eq", "ne") and {a.kind, b.kind} == {"jv", "bool"}:
                # (a bool as its JSON value: Python's ==, True == 1; see P_jeq)
                self.helpers.add("jeq")
                x, y = (self._as_jv(t, f"comparison {op}") for t in (a, b))
                c = f"{self.p}_jeq(&o, {x}, {y})"
                return _T("bool", c if op == "eq" else f"!{c}")
            if op in ("in", "notin") and b.kind == "strs":  # (a list, a dict: not narrowed)
                c = self._contains(a, b, e.left)
                return _T("bool", c if op == "in" else f"!{c}")
            a, b = self._narrow(a), self._narrow(b)
        if op in _ORDERS and {a.kind, b.kind} <= {"str", "cat"}:
            return self._order_values(a, b, op)
        if op in ("eq", "ne") and a.kind == b.kind == "str":
            self.helpers.add("eq")
            c = f"{self.p}_eq({a.c}, {b.c})"
            return _T("bool", c if op == "eq" else f"!{c}")
        if op in ("eq", "ne") and {a.kind, b.kind} <= {"str", "cat"}:
            self.helpers.add("eq_cat")
            c = f"{self.p}_eq_cat({self._array(a)}, {self._array(b)})"
            return _T("bool", c if op == "eq" else f"!{c}")
        if op in ("eq", "ne") and {a.kind, b.kind} in ({"acc", "str"}, {"acc", "cat"},
                                                        {"segs", "str"}, {"segs", "cat"}):
            acc, other = (a, b) if a.kind in ("acc", "segs") else (b, a)
            self.helpers.add("eq_acc")
            c = f"{self.p}_eq_acc(st, {self._segments(acc)}, {self._array(other)})"
            return _T("bool", c if op == "eq" else f"!{c}")
        if op in ("eq", "ne") and {a.kind, b.kind} <= {"acc", "segs"}:
            self.helpers.add("eq_segs")
            c = f"{self.p}_eq_segs(st, {self._segments(a)}, {self._segments(b)})"
            return _T("bool", c if op == "eq" else f"!{c}")
        if op in ("eq", "ne") and a.kind == b.kind == "msg":
            self.helpers.add("msg_eq")
            c = f"{self.p}_msg_eq(st, &o, {a.c}, {b.c})"
            return _T("bool", c if op == "eq" else f"!{c}")
        ops = {"eq": "==", "ne": "!=", "lt": "<", "lteq": "<=", "gt": ">", "gteq": ">="}
        if op in ops and "bool" in (a.kind, b.kind) and {a.kind, b.kind} <= {"bool", "int", "iu"} \
                and a.kind != b.kind:  # (Python's: a bool an int, 0 / 1)
            a, b = (_T("int", f"((long)({x.c}))") if x.kind == "bool" else x for x in (a, b))
        if op in ops and {a.kind, b.kind} <= {"int", "iu"} and op not in ("eq", "ne"):
            a, b = self._int(a, e.left), self._int(b, right)  # (an ordering of undefined fails)
        if op in ops and {a.kind, b.kind} <= {"int", "iu"}:
            # (==: undefined, no int, equals only undefined)
            # Through a function: a comparison the C compiler sees to be
            # always true or false (x == x, x != 1 || x != 2) is a warning.
            self.helpers.add("cmp")
            return _T("bool", f"({self.p}_cmp({a.c}, {b.c}) {ops[op]} 0)")
        if op in ("eq", "ne") and a.kind == b.kind == "bool":
            return _T("bool", f"({a.c} {ops[op]} {b.c})")
        if op in ("eq", "ne") and "iu" in (a.kind, b.kind) \
                and ({a.kind, b.kind} - {"iu"}) <= {"str", "cat", "strs", "msgs"}:
            # A number maybe undefined (-2147483647 - 1, see P_iu) and a
            # string, none, undefined, the messages: equal only undefined to
            # undefined (Jinja's), both evaluated. (A message maybe beyond
            # the end, undefined: not translated.)
            t, other = (a, b) if a.kind == "iu" else (b, a)
            undef = f"(({t.c}) == -2147483647L - 1)"
            if other.kind == "str":
                c = f"({undef} & ({other.c}.k == 0))"
            else:
                c = f"((void){undef}, {self._never(other, f'comparison {op}')})"
            return _T("bool", c if op == "eq" else f"!{c}")
        if op in ("eq", "ne") and {a.kind, b.kind} & {"bool", "int"} and a.kind != b.kind \
                and ({a.kind, b.kind} - {"bool", "int"}) \
                <= {"str", "cat", "strs", "msg", "msgs", "msgn"}:
            # A bool, a number and a string, none, undefined, a message, the
            # messages: never equal (Python's), both evaluated (either may fail).
            t, other = (a, b) if a.kind in ("bool", "int") else (b, a)
            if other.kind == "msgn":  # (its index evaluated)
                self.helpers.add("cmp")
                never = f"({self.p}_cmp((long)({other.c}), 0L) == 2)"
            else:
                never = self._never(other, f"comparison {op}")
            c = f"((void)({t.c}), {never})"
            return _T("bool", c if op == "eq" else f"!{c}")
        if op in ("in", "notin"):
            c = self._contains(a, b, e.left)
            return _T("bool", c if op == "in" else f"!{c}")
        raise TemplateUnsupported(f"comparison {op} of {a.kind} and {b.kind}")

    def _piece(self, t: _T) -> _T:
        """A split's (kind strs) first piece: its string evaluated (none,
        undefined: the error flag), a string (kind 2) where it is one (of
        whitespace, maybe without a piece: the string itself)."""
        if t.part:
            self.helpers.add("part")
            assert t.sep is not None
            last = "true" if t.part == 2 else "false"
            return _T("str", f"{self.p}_part(&o, {t.c}, {c_string(t.sep)}, {len(t.sep)}, 0, "
                             f"{last})")
        if t.sep == b"" or t.keep is not None:
            self.helpers.add("mstr")
            return _T("str", f"{self.p}_mstr(&o, {t.c})")
        name = "rsplit" if t.rev else "split"
        self.helpers.add(name)
        assert t.sep is not None
        return _T("str", f"{self.p}_{name}(&o, {t.c}, {c_string(t.sep)}, {len(t.sep)}, 0, "
                         f"{t.msplit}L)")

    def _never(self, t: _T, what: str) -> str:
        """C condition, always false, evaluating *t* (it may fail); *what*:
        the construct (for the refusal)."""
        if t.kind == "strs":
            t = self._piece(t)
        if t.kind in ("int", "bool", "msgs", "msg"):  # a number: compared, never 2
            self.helpers.add("cmp")
            return f"({self.p}_cmp((long)({self._number(t)}), 0L) == 2)"
        if t.kind in ("str", "cat"):  # (every part evaluated) no kind 3
            c = f"(({self._literal_array(t)})[0])" if t.kind == "cat" else t.c
            return f"({c}.k == 3)"
        raise TemplateUnsupported(f"{what} of {t.kind}")

    def _contains(self, a: _T, b: _T, left: ir.Expr) -> str:
        """C condition: Python's ``a in b`` (*left*: a's expression) of a
        message (a dict: a key of it, the fields the C API sets), of the
        messages (dicts: a number, a string never), of undefined (no
        items), of strings (a substring)."""
        def false() -> str:  # both evaluated (may fail), in turn
            return f"((void){self._never(a, 'comparison in')}, {self._never(b, 'comparison in')})"

        if b.kind == "str" and b.known == 0:
            return false()
        if b.kind == "strs" and a.kind in ("str", "cat", "jv", "int", "iu", "bool"):
            # a piece equal to a (of a number, a bool, none never), in no
            # scratch (see P_pin; of undefined, none Jinja's error)
            self.helpers.add("pin")
            return (f"{self.p}_pin(&o, {self._split_args(b)}, "
                    f"{self._as_jv(a, 'comparison in')})")
        if b.kind == "msgs" and a.kind in ("int", "bool", "str", "cat"):
            return false()  # (a message a dict: never equal to a number, a string)
        if b.kind == "msg":
            if a.kind in ("int", "bool") or a.kind == "str" and a.known is not None:
                return false()  # no key of the message (hashable: no error)
            if a.kind == "str" and isinstance(left, ir.Const):
                if left.value not in self.fields:  # the C API sets no other field
                    return false()
                self.helpers.add("has")
                return f"{self.p}_has(st, {b.c}, {self.fields.index(left.value)})"
        if a.kind in ("str", "cat") and b.kind in ("str", "cat"):
            self.helpers.add("in")
            return f"{self.p}_in(&o, {self._array(a)}, {self._array(b)})"
        strings = ("str", "cat", "acc", "segs")
        if a.kind in strings and b.kind in strings:  # one a growing string
            self.helpers.add("in_acc")
            return f"{self.p}_in_acc(&o, st, {self._segments(a)}, {self._segments(b)})"
        raise TemplateUnsupported(f"comparison in of {a.kind} and {b.kind}")

    def _iterable(self, t: _T, name: str = "iterable") -> _T:
        """``is iterable``: a string, undefined (iterates as empty), the
        messages, a message, a loop; not none, a bool, an int, a
        namespace.  ``is sequence`` (*name*): as it, but not a loop nor a
        selection not listed."""
        if t.kind == "str" and t.known is not None:
            return _T("bool", "true" if t.known == 0 else "false")
        if t.kind in ("str", "cat"):
            c = f"(({self._literal_array(t)})[0])" if t.kind == "cat" else t.c
            return _T("bool", f"({c}.k != 1)")
        if t.kind == "sel":  # a selection: iterable; a sequence once listed
            return self._known(t, name == "iterable" or t.listed)
        if t.kind in ("acc", "segs", "msgs", "msg", "loop", "bool", "int", "ns", "strs"):
            return self._known(t, t.kind in ("acc", "segs", "msgs", "msg", "strs")
                               or t.kind == "loop" and name == "iterable")
        raise TemplateUnsupported(f"test {name} of {t.kind}")

    def _known(self, t: _T, value: bool) -> _T:
        """A test's result *value* known from *t*'s kind: *t* still
        evaluated (an int, a message index may fail: % 0)."""
        if t.kind in ("int", "iu", "bool", "msgs", "msg"):  # a number: compared, never 2
            self.helpers.add("cmp")
            return _T("bool", f"({self.p}_cmp((long)({self._number(t)}), 0L) "
                              f"{'!=' if value else '=='} 2)")
        if t.kind == "strs":  # its string evaluated: a list (of none, undefined: fails)
            return _T("bool", f"({self._piece(t).c}.k {'==' if value else '!='} 2)")
        if t.kind == "segs":  # its parts evaluated (one not a string: the error flag)
            self.helpers.add("seg")
            return _T("bool", f"((void)(const struct {self.p}_seg[]){{{', '.join(t.segs or [])}}}, "
                              f"{'true' if value else 'false'})")
        return _T("bool", "true" if value else "false")

    def _expr_Test(self, e: ir.Test) -> _T:
        if e.args or e.kwargs:
            raise TemplateUnsupported(f"test {e.name} with arguments")
        cond = self._split(e.operand)
        if cond is not None:  # per branch
            a, b = (self.truth(ir.Test(e.name, x)) for x in (cond.then, cond.else_))
            return _T("bool", f"({self.truth(cond.test)} ? {a} : {b})")
        if generator(e.operand) and e.name in GENERATOR_TESTS:  # (not iterated: evaluated)
            value = "true" if GENERATOR_TESTS[e.name] else "false"
            return _T("bool", f"({self._generator_truth(e.operand)} && {value})")
        t = self.jexpr(e.operand)
        if t.kind == "jv":
            return self._json_test(e.name, t)
        if t.kind == "iu":
            return self._iu_test(e.name, t)
        if e.name in ("iterable", "sequence"):
            return self._iterable(t, e.name)
        if e.name in ("true", "false") and t.kind == "bool":  # (Python's identity)
            return _T("bool", f"({t.c})" if e.name == "true" else f"(!({t.c}))")
        if e.name in ("integer", "boolean", "number", "float", "true", "false") \
                and t.kind != "cond":
            # Known by the kind (Jinja's: a bool no integer, but a number;
            # only a value of the tools a float), still evaluated (the
            # operand may fail).
            value = t.kind in {"integer": ("int",), "boolean": ("bool",),
                               "number": ("int", "bool"), "float": (), "true": (),
                               "false": ()}[e.name]
            if t.kind == "str" and _VAR.fullmatch(t.c):  # (a variable: nothing to evaluate)
                return _T("bool", "true" if value else "false")
            if t.kind in ("str", "cat"):
                c = self._literal_array(t) if t.kind == "cat" else t.c
                return _T("bool", f"((void)({c}), {'true' if value else 'false'})")
            return self._known(t, value)
        if e.name == "mapping":  # a message (a dict) in range; nothing else
            if t.kind in ("msg", "msgn"):
                return _T("bool", f"({t.c} < st->n)")
            if t.kind in ("acc", "loop", "ns"):
                return _T("bool", "false")
            if t.kind == "segs":
                return self._known(t, False)
            return _T("bool", self._never(t, "test mapping"))
        if t.kind in ("str", "cat"):
            kinds = {"defined": "!= 0", "undefined": "== 0", "none": "== 1", "string": "== 2"}
            if e.name in kinds and t.kind == "str" and t.known is not None:
                value = {"defined": t.known != 0, "undefined": t.known == 0,
                         "none": t.known == 1, "string": False}[e.name]
                return _T("bool", "true" if value else "false")
            if e.name in kinds:
                # Of a "cat" every part is evaluated (one not a string: the
                # error flag), its first part's kind the result.
                c = f"(({self._literal_array(t)})[0])" if t.kind == "cat" else t.c
                return _T("bool", f"({c}.k {kinds[e.name]})")
        elif t.kind in ("acc", "segs") and e.name in ("defined", "undefined", "none", "string"):
            # A growing string (+ strings): always a string.
            return self._known(t, e.name in ("defined", "string"))
        elif t.kind == "msgn" and e.name in ("defined", "undefined", "none"):
            # (out of range: none its own index, else undefined)
            c = {"defined": f"({t.c} < st->n || {t.c} == {_NONE_MSG})",
                 "undefined": f"({t.c} >= st->n && {t.c} != {_NONE_MSG})",
                 "none": f"({t.c} == {_NONE_MSG})"}[e.name]
            if not _VAR.fullmatch(t.c):  # (evaluated twice)
                raise TemplateUnsupported(f"test {e.name} of a message or none not a variable")
            return _T("bool", c)
        elif t.kind == "msg" and e.name in ("defined", "undefined"):
            return _T("bool", f"({t.c} {'<' if e.name == 'defined' else '>='} st->n)")
        elif t.kind != "cond" and e.name in ("defined", "undefined", "none", "string"):
            # A bool, an int, the messages: defined, not none, not a string.
            return self._known(t, e.name == "defined")
        raise TemplateUnsupported(f"test {e.name} of {t.kind}")

    def _iu_test(self, name: str, t: _T) -> _T:
        """``is <name>`` of an int or undefined: defined, an integer, a
        number (not undefined); undefined, iterable, sequence (undefined); no other
        test passes."""
        if name in ("defined", "integer", "number", "undefined", "iterable", "sequence"):
            self.helpers.add("iu_def")
            c = f"{self.p}_iu_def({t.c})"
            return _T("bool", c if name in ("defined", "integer", "number") else f"!{c}")
        if name in ("none", "string", "boolean", "mapping", "float", "true", "false"):
            return self._known(t, False)
        raise TemplateUnsupported(f"test {name} of {t.kind}")

    def _json_test(self, name: str, t: _T) -> _T:
        """``is <name>`` of a value of the tools (see :func:`P_jtest`)."""
        kinds = {"defined": "!= 0", "undefined": "== 0", "none": "== 1", "string": "== 2"}
        if name in kinds:  # (a string decoded: kind 2)
            return _T("bool", f"({t.c}.k {kinds[name]})")
        tests = {"mapping": 0, "iterable": 1, "sequence": 2, "number": 3, "boolean": 4,
                 "integer": 5, "float": 6, "true": 7, "false": 8}
        if name not in tests:
            raise TemplateUnsupported(f"test {name} of a value of the tools")
        self.helpers.add("jtest")
        return _T("bool", f"{self.p}_jtest({t.c}, {tests[name]})")

    # --- statements ----------------------------------------------------

    def emit(self, line: str) -> None:
        self.lines.append("    " * self.indent + line)

    def block(self, body: list[ir.Stmt]) -> None:
        self.indent += 1
        for s in body:
            self.stmt(s)
        self.indent -= 1

    def stmt(self, s: ir.Stmt) -> None:
        getattr(self, f"_stmt_{type(s).__name__}")(s)

    def _stmt_UnsupportedStmt(self, s: ir.UnsupportedStmt) -> None:
        raise TemplateUnsupported(s.reason)

    def _stmt_Text(self, s: ir.Text) -> None:
        self._put(s.data)

    def _stmt_Raise(self, s: ir.Raise) -> None:
        self.emit(self._fail())

    def _put(self, data: bytes) -> None:
        if not data:
            return
        self.helpers.add("put")
        for i in range(0, len(data), LITERAL_MAX):
            chunk = data[i:i + LITERAL_MAX]
            self.emit(f"{self.p}_put(&o, {c_string(chunk)}, {len(chunk)});")

    def _stmt_Out(self, s: ir.Out) -> None:
        """Append the expression's text (Jinja's ``str`` of its value)."""
        cond = self._split(s.expr)
        if cond is not None:  # per branch
            self._stmt_If(ir.If([(cond.test, [ir.Out(cond.then)])], [ir.Out(cond.else_)]))
            return
        if isinstance(s.expr, ir.Filter) and s.expr.name == "tojson" \
                and json_options(s.expr) is not None:
            # transformers' tojson of a string, none, undefined, a bool, a
            # value of the tools: written as escaped (no string of it kept).
            t = self.jexpr(s.expr.operand)
            if t.kind == "jv":
                self._put_json(t, self._json_opts(s.expr))
                return
            t = self._narrow(t)
            if t.kind in ("str", "cat") and not json_options(s.expr):  # (a + b: one string)
                self._put_json(t)
                return
            if t.kind == "bool":
                self._put_json(t)
                return
        if isinstance(s.expr, ir.MacroCall) and not _as_parts(s.expr.body, kept=self._kept):
            # (in place; a call of statements its first argument evaluates
            # first: captured before)
            if s.expr.args and self._hoist(s.expr.args[0], lambda: self._stmt_Out(s)):
                return
            self._macro_out(s.expr)
            return
        if self._hoist(s.expr, lambda: self._stmt_Out(s)):
            return
        if isinstance(s.expr, ir.FnCall):  # written in place
            name, a, d = self._fn_call(s.expr)
            self.emit(f"(void){name}(&o, st, {a}, {d});")
            return
        v = self.values.get(s.expr)
        if _is_add(s.expr) and not (v is not None and v.kinds == {"int"}) \
                and not self._values_sum(s.expr) and not self._lists_add(s.expr):
            # (a sum of values, of lists: a value, below)
            self._concat(s.expr)
            return
        if _is_add(s.expr) and self._values_sum(s.expr) and self._put_values_sum(s.expr):
            return
        t = self.jexpr(s.expr)
        if t.kind == "jv":  # Jinja's str of it
            self.helpers.add("jput")
            self.emit(f"{self.p}_jput(&o, {t.c});")
            return
        if t.data is not None:
            self._put(t.data)
        elif t.kind == "str":
            self.helpers.add("put_v")
            self.emit(f"{self.p}_put_v(&o, {t.c});")
        elif t.kind == "cat":  # a variable: its empty parts put nothing
            self._put_parts(t.pieces())
        elif t.kind == "acc":
            self._put_acc(t)
        elif t.kind == "segs":
            self._put_segs(t)
        elif t.kind == "bool":
            self.helpers.add("put")
            self.emit(f'if ({_cond(t.c)}) {self.p}_put(&o, "True", 4); '
                      f'else {self.p}_put(&o, "False", 5);')
        elif t.kind in ("int", "iu"):
            if not _simple(t.c):
                # Evaluated once (_decimal evaluates per digit): a temporary.
                c = f"v{len(self.decls)}"
                self.decls.append(f"long {c} = 0L;")
                self.emit(f"{c} = {t.c};")
                t = _T(t.kind, c)
            self._put_parts(self._decimal(t, self._bounds(s.expr)).pieces())
        elif t.kind == "sel" and t.listed and v is not None and v.value == ():
            self._put(b"[]")  # (a list of a selection known empty: see analyze)
        else:
            raise TemplateUnsupported(f"output of {t.kind}")

    def _put_values_sum(self, e: ir.BinOp) -> bool:
        """An output of ``a + b + ...`` of values of the tools: of strings
        each written (not joined in scratch), else Jinja's str of their sum
        (see P_jadd); the operands evaluated once.  False: not all of them
        values (written as another sum)."""
        p = self.p
        values = [self._sum_value(x) for x in _operands(e)]
        if not all(t.kind == "jv" for t in values):
            return False
        names = []
        for t in values:
            if _simple(t.c):
                names.append(t.c)
                continue
            c = f"v{len(self.decls)}"
            self.decls.append(f"struct {p}_v {c} = {{0, 0, 0}};")
            self.emit(f"{c} = {t.c};")
            names.append(c)
        self.helpers |= {"put_v", "jput", "jadd"}
        self.emit(f"if ({' && '.join(f'{c}.k == 2' for c in names)}) {{")
        for c in names:
            self.emit(f"    {p}_put_v(&o, {c});")
        self.emit("} else {")
        total = names[0]
        for c in names[1:]:
            total = f"{p}_jadd(&o, {total}, {c})"
        self.emit(f"    {p}_jput(&o, {total});")
        self.emit("}")
        return True

    def _lists_add(self, e: ir.BinOp) -> bool:
        """Whether ``a + b`` is maybe of lists (an operand known to be one
        maybe: Python's list +, see _add, its kinds), not of strings only."""
        return any(k != TOP.kinds and k & {"slist", "list"}
                   for k in (self.values.get(x, TOP).kinds for x in _operands(e)))

    def _concat(self, e: ir.BinOp) -> None:
        """``a + b`` of strings: Python's ``+``; any other operand (none,
        undefined) raises an error in Jinja.  An operand ``x | tojson`` (as
        in an output of it alone) is a string: written escaped, its error
        the error flag."""
        self._str_or_number_add(e)
        typed = []
        for x in _operands(e):
            json = self._json_operand(x)
            typed.append(json if json is not None else self._narrow(self._operand(x)))
        for t in typed:
            if t.kind not in ("str", "cat", "acc", "segs", "json"):  # (a growing string: a string)
                raise TemplateUnsupported(f"+ of {t.kind}")
        # All operands are checked before anything is written, as Jinja
        # evaluates the whole expression first (of a "cat" its first part).
        checks = [t.pieces()[0].c for t in typed
                  if t.kind not in ("acc", "segs", "json")
                  and t.pieces()[0].data is None and not t.pieces()[0].string]
        if checks:
            cond = " || ".join(f"{c}.k != 2" for c in checks)
            self.emit(f"if ({cond})")
            self.emit(f"    {self._fail()}")
        for t in typed:
            if t.kind == "acc":
                self._put_acc(t)
            elif t.kind == "segs":
                self._put_segs(t)
            elif t.kind == "json":
                assert t.parts is not None
                self._put_json(t.parts[0], t.opts)
            else:
                self._put_parts(t.pieces())

    def _json_operand(self, e: ir.Expr) -> _T | None:
        """*e* if it is ``x | tojson`` the output writes (kind json, its
        operand the part): of a string (none, undefined; ensure_ascii false)
        or a bool; None if not ``tojson`` with known options; else refused."""
        if not (isinstance(e, ir.Filter) and e.name == "tojson"):
            return None
        ensure_ascii = json_options(e)
        if ensure_ascii is None:
            return None
        t = self.jexpr(e.operand)
        if t.kind == "bool" or (t.kind in ("str", "cat") and not ensure_ascii):
            return _T("json", "", parts=[t])
        if t.kind in ("str", "cat"):  # (ensure_ascii: as a value, see _put_json)
            return _T("json", "", parts=[_T("jv", self._as_jv(t, "filter tojson"))],
                      opts=self._json_opts(e))
        if t.kind == "jv":
            return _T("json", "", parts=[t], opts=self._json_opts(e))
        raise TemplateUnsupported(f"filter tojson of {t.kind}")

    def _put_json(self, t: _T, opts: tuple[int, bool, str, bool] | None = None) -> None:
        """Write transformers' tojson of *t* (a string, none, undefined, a
        bool, a value of the tools: *opts* indent, ensure_ascii, separators
        and sort_keys)."""
        if t.kind == "jv":
            assert opts is not None
            self.helpers.add("jdump")
            self.emit(f"{self.p}_jdump(&o, &o, {t.c}, {opts[0]}L, "
                      f"{'true' if opts[1] else 'false'}, {opts[2]}, "
                      f"{'true' if opts[3] else 'false'});")
        elif t.kind == "bool":
            self.helpers.add("put")
            self.emit(f'if ({_cond(t.c)}) {self.p}_put(&o, "true", 4); '
                      f'else {self.p}_put(&o, "false", 5);')
        else:
            self.helpers.add("put_json")
            self.emit(f"{self.p}_put_json(&o, {self._array(t)});")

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
        assert t.parts is not None
        self._put_parts(t.parts)
        for seg in self.segments.get(key, []):
            if seg[0] == "local":
                self._put_parts([_T("str", f"{seg[1]}[{k}]") for k in range(seg[2])])
                continue
            if seg[0] == "items":
                self.j = True
                self.helpers.add("put_v")
                self.emit(f"for (j = 0; j < {seg[3]}; j++)")
                self.emit(f"    {self.p}_put_v(&o, {seg[2]}p[j]);")
                continue
            # Its columns are known once its loop is translated (an append
            # after this read): a marker, expanded by _source.
            self.j = True
            self.helpers.add("put_v")
            self.emit(f"{_SEG}{id(seg)}")
            self.markers[id(seg)] = seg

    def _put_segs(self, t: _T) -> None:
        """Append a value of segments (kind segs; its parts strings)."""
        self.helpers |= {"put_segs", "put_v"}
        self.emit(f"{self.p}_put_segs(&o, st, {self._segments(t)});")

    def _segments(self, t: _T) -> str:
        """A growing string so far, as the C array of its segments and their
        count: its initial parts, the parts of each append at the top level,
        the columns of each loop (known once the loop is translated: a
        marker, expanded by _source)."""
        segs = self._seg_list(t)
        return f"(const struct {self.p}_seg[]){{{', '.join(segs)}}}, {len(segs)}"

    def _seg_list(self, t: _T) -> list[str]:
        """The segments (C initializers) of *t*: of a "segs" its own; of a
        growing string so far its initial parts, then its appends; of a
        string or "cat" its parts."""
        if t.kind == "segs":
            assert t.segs is not None
            return t.segs
        if t.kind != "acc":
            return [f"{{{self._literal_array(t)}, {len(t.pieces())}, 0, 0}}"]
        assert t.parts is not None
        segs = [f"{{{self._literal_array(_T('cat', '', parts=t.parts))}, {len(t.parts)}, 0, 0}}"
                ] if t.parts else []  # (none: of one set again, see _new_attr)
        for seg in self.segments.get(tuple(t.c.split(".")), []):
            if seg[0] == "local":
                segs.append(f"{{{seg[1]}, {seg[2]}, 0, 0}}")
            elif seg[0] == "items":
                segs.append(f"{{{seg[2]}p, {seg[3]}, 0, 0}}")
            else:
                self.markers[id(seg)] = seg
                segs.append(f"{{0, {_COLS}{id(seg)}\0, {int(seg[3])}}}")
        return segs

    def _literal_array(self, t: _T) -> str:
        """A C array (compound literal) of *t*'s parts (str: one)."""
        parts = t.pieces()
        return f"(const struct {self.p}_v[]){{{', '.join(x.c for x in parts)}}}"

    def _array(self, t: _T) -> str:
        """A C array of *t*'s parts and their count (str: one)."""
        return f"{self._literal_array(t)}, {len(t.pieces())}"

    def _set_here(self, sym: ir.Sym) -> None:
        """*sym* is set at this point: surely set after it (in an if's
        branch: if set in every branch)."""
        frame = self.frames[-1]
        if frame.branches:
            frame.branches[-1].add(sym)
        else:
            self.sure[sym] = True

    def _stmt_If(self, s: ir.If) -> None:
        frame = self.frames[-1]
        sets = []

        def branch(body):
            frame.branches.append(set())
            self.block(body)
            sets.append(frame.branches.pop())

        # Its branches known not taken are removed before (.fold).
        if self._hoist(s.branches[0][0], lambda: self._stmt_If(s)):
            return  # (the first test's call captured before the if)
        for i, (test, _) in enumerate(s.branches[1:], 1):
            if _statements_call(test, kept=self._kept) is not None:
                # (its call evaluated where reached: in the else of the tests
                # before it)
                self._stmt_If(ir.If(s.branches[:i], [ir.If(s.branches[i:], s.orelse)]))
                return
        else_ = s.orelse
        for i, (test, body) in enumerate(s.branches):
            c = _cond(self.truth(test))
            self.emit(f"if ({c}) {{" if i == 0 else f"}} else if ({c}) {{")
            branch(body)
        if else_:
            self.emit("} else {")
            branch(else_)
        self.emit("}")
        # Set in every branch, else included: surely set after the if (in
        # the enclosing branch, if any).
        for sym in set.intersection(*sets) if else_ else set():
            self._set_here(sym)

    def _kept(self, e: ir.Expr) -> bool:
        """Whether *e* may be a list, a dict, a value of the tools: set in a
        macro's body, its value kept in a C variable (built once; see
        _as_parts)."""
        v = self.values.get(e)
        return v is not None and bool(v.kinds & {"slist", "list", "json"})

    def _stmt_Set(self, s: ir.Set) -> None:
        """``{% set name = value %}``: a C variable of the scope (a for
        body: per iteration, starting with the outer value, as Jinja)."""
        sym = s.sym
        if isinstance(s.expr, ir.Namespace):
            self._namespace(sym, s.expr)
            return
        if self._hoist(s.expr, lambda: self._stmt_Set(s)):  # (each call of a chain)
            return
        self._assign(sym, self.jexpr(s.expr))

    def _hoist(self, e: ir.Expr, rest: Callable[[], None]) -> bool:
        """Whether *e* evaluates first a call of a macro whose body is not
        one expression (see _statements_call, e.g. ``f(x) | trim``, ``set x
        = f(x)``): the call captured (see _capture), *rest* (the statement
        of *e*) translated with the call its text, in the capture's
        scope.  (Jinja evaluates the call before anything else of *e*: its
        effects, an error, come first all the same.)"""
        call = _statements_call(e, self.hoisted.keys(), self._kept)
        if call is None:
            return False
        self.emit("{")
        self.indent += 1
        self.hoisted[id(call)] = _T("str", self._capture(call))
        try:
            rest()
        finally:
            del self.hoisted[id(call)]
        self.indent -= 1
        self.emit("}")
        return True

    def _capture(self, call: ir.MacroCall) -> str:
        """The output of *call* (its body not one expression, see _as_parts)
        as a string, the C variable of it (of the current scope): the body in
        place (_macro_out), its output written to the rest of the output
        buffer (o, the output saved in oc<k>, see P_capture_start), then
        copied to scratch (P_capture), o restored.  (No break / continue
        leaves it: lower.)"""
        if self.fn is not None:  # (P_fstr measures its output first: no buffer to capture in)
            raise TemplateUnsupported(f"{_named(call.name)} of statements in a recursive macro")
        p, k = self.p, self.ocs
        self.ocs += 1
        self.helpers.add("capture")
        self.emit(f"struct {p}_v cv{k};")
        self.emit("{")
        self.indent += 1
        self.emit(f"struct {p}_out oc{k} = o;")
        self.emit(f"o = {p}_capture_start(&oc{k});  /* (the output's from here) */")
        self._macro_out(call)
        self.emit(f"cv{k} = {p}_capture(&oc{k}, &o);")
        self.emit(f"o = oc{k};")
        self.indent -= 1
        self.emit("}")
        self.emit(f"(void)cv{k};")  # (an argument the macro never reads: unread)
        return f"cv{k}"

    def _assign(self, sym: ir.Sym, t: _T) -> None:
        """Set *sym* to *t* (see _stmt_Set)."""
        t = self._copied(t)
        if sym.name in self.mixed:  # (the messages as a value: see mixed_names)
            t = self._as_value(t)
        outer: _T | None = None
        known = False  # (outer computed: translated once)
        if sym.name in self.ropes:
            if sym not in self.vars:
                outer, known = self._outer(sym), True
            if not self._rope_over_value(sym, outer, t):
                self._assign_cat(sym, self._narrow(t), outer)
                return
            t = self._one(t)  # (over a value: joined, a value)
        if t.kind == "cat":  # a rope after all (see _Rope)
            raise _Rope(sym.name)
        if sym in self.msgn_syms:  # (see _msgn)
            m = self._msgn(t)
            if m is None:
                raise TemplateUnsupported(f"variable {sym.name} set to msgn and {_kind(t)}")
            t = _T("msgn", m)
        var = self.vars.get(sym)
        if t.kind == "bool" and var is not None and var.kind == "cond":
            t = _T("cond", t.c)  # (a bool a condition too: only its truth read)
        elif t.kind == "cond" and var is not None and var.kind == "bool":
            # Read as a bool before (Jinja's for scope: in the order of the
            # template), from here only its truth.
            var = self.vars[sym] = _T("cond", var.c)
        ctypes = {"str": (f"struct {self.p}_v", "{0, 0, 0}"), "bool": ("bool", "false"),
                  "cond": ("bool", "false"),  # (its truth value: see _and_or)
                  "int": ("long", "0"), "iu": ("long", _UNDEF_INT),
                  "msgs": ("size_t", "0"), "msg": ("size_t", "0"), "msgn": ("size_t", "0"),
                  "sel": ("size_t", "0"), "jv": (f"struct {self.p}_v", "{0, 0, 0}"),
                  "strs": (f"struct {self.p}_v", "{0, 0, 0}")}  # (a split: its string)
        if t.kind not in ctypes:
            raise TemplateUnsupported(f"set of {t.kind}")
        if t.kind == "sel" and not t.listed:  # (Jinja's generator: its first use consumes it)
            raise TemplateUnsupported("set of a selection not a list")
        if var is None and sym in self.iu_syms and _undefined_or_int(t):
            t = self._as_iu(t)  # (set to undefined somewhere)
        if var is None:
            if not known:
                outer = self._outer(sym)
            if outer is not None and (outer.kind, t.kind) == ("jv", "str"):
                t = _T("jv", t.c)  # (a string a value too: its C variable the outer's kind)
            elif outer is not None and outer.kind in ("str", "jv") and outer.spec is None \
                    and t.kind in ("bool", "int"):  # (as a value: see below)
                t = _T("jv", self._as_jv(t, f"variable {sym.name} set to"))
            c = f"v{len(self.decls)}"
            # Zero (str: undefined) from the start: never read indeterminate.
            ctype, zero = ctypes[t.kind]
            self.decls.append(f"{ctype} {c} = {zero};")
            end = None
            if t.kind == "msgs" and (sym in self.ended or t.end is not None or outer is not None
                                     and outer.kind == "msgs" and outer.end is not None):
                end = f"v{len(self.decls)}"  # (its end: st->n where set to none)
                self.decls.append(f"size_t {end} = 0;")
            var = self.vars[sym] = _T(t.kind, c, spec=t.spec, listed=t.listed,  # (sel: its test)
                                      sep=t.sep, msplit=t.msplit, rev=t.rev, keep=t.keep,
                                      part=t.part,
                                      end=end)
            if outer is not None and t.kind == "iu" and _undefined_or_int(outer):
                init = f"{c} = {self._as_iu(outer).c};"
            elif outer is not None and (outer.kind == t.kind and (
                    outer.spec, outer.listed, outer.sep, outer.msplit, outer.rev, outer.keep,
                    outer.part) == (t.spec, t.listed, t.sep, t.msplit, t.rev, t.keep, t.part)
                    or (outer.kind, t.kind) in (("str", "jv"), ("msg", "msgn"))):
                # (a string a value too; a message one or none)
                init = f"{c} = {outer.c};"  # (a split, a selection: read as the new one's)
                if end is not None:
                    init += f" {end} = {self._end(outer)};"
            elif outer is not None:  # its C value not the new one's: read before
                # the set (not sure), not translated (see _value)
                self.lost.add(sym)
                init = None
            elif self._start(sym) is not None \
                    and not isinstance(self._start(sym), ir.Undefined):
                # its start (not undefined) not translated (outer None):
                # read before the set not, see _value
                init = None
            elif t.kind in ("str", "jv", "iu") and len(self.frames) > 1:  # per iteration
                init = f"{c} = {_UNDEF_INT if t.kind == 'iu' else f'(struct {self.p}_v){zero}'};"
            elif t.kind in ("str", "jv", "iu"):
                init = ""  # the template's: undefined from the declaration
            else:
                init = None
            self._init(init)
            self.sure[sym] = init is not None
        elif var.kind == "iu" and _undefined_or_int(t):
            t = self._as_iu(t)
        elif var.kind in ("str", "jv") and var.spec is None and t.kind in ("bool", "int"):
            # A bool, an int as a value (Python's: JSON's true, false, its
            # digits); a string read as a string before (in the order of the
            # template), a value from here (the same C variable).
            t = _T("jv", self._as_jv(t, f"variable {sym.name} set to"))
            var = self.vars[sym] = _T("jv", var.c)
        elif var.kind == "jv" and t.kind == "str":
            pass  # (a string a value too)
        elif var.kind == "str" and t.kind == "jv" and var.spec is None:
            # Read as a string before (in the order of the template: Jinja's
            # for scope), a value from here (the same C variable: a string a
            # value too).
            var = self.vars[sym] = _T("jv", var.c)
        elif var.kind != t.kind or (var.spec, var.listed, var.sep, var.msplit, var.rev,
                                    var.keep, var.part) != (t.spec, t.listed, t.sep, t.msplit,
                                                            t.rev, t.keep, t.part):
            raise TemplateUnsupported(f"variable {sym.name} set to {var.kind} and {t.kind}")
        if var.kind == "msgs" and var.end is None and t.end is not None:
            raise TemplateUnsupported(f"variable {sym.name} set to a slice of the messages "
                                      "with an end")
        if var.kind == "msgs" and var.end is not None:
            # Its start and end of the old ones (x = x[a:b]): the one set
            # second first, in a temporary; a slice's end of its start's
            # variable (evaluated once).
            old = re.compile(rf"\b(?:{var.c}|{var.end})\b")
            first, second = (t.c, None) if t.to is not None else (self._end(t), t.c)
            if old.search(first) or any(old.search(x) for x in t.to or (second or "",)):
                tmp = f"v{len(self.decls)}"
                self.decls.append(f"size_t {tmp} = 0;")
                self.emit(f"{tmp} = {first};")
                first = tmp
            elif t.to is not None:  # (the start first: its end of its variable)
                self.emit(f"{var.c} = {first};")
                first = var.c
            if t.to is not None:
                self.emit(f"{var.end} = {self._to(first, t.to)};")
                if first != var.c:
                    self.emit(f"{var.c} = {first};")
            else:
                self.emit(f"{var.c} = {t.c};")
                self.emit(f"{var.end} = {first};")
        else:
            self.emit(f"{var.c} = {t.c};")
        if t.kind == "strs":  # a split of none, undefined: Jinja's error at the set
            self.emit(f"if ({var.c}.k != 2)")
            self.emit(f"    {self._fail()}")
        self._set_here(sym)

    @staticmethod
    def _as_iu(t: _T) -> _T:
        """An int, int or undefined, or undefined *t* as kind iu."""
        return _T("iu", _UNDEF_INT if t.kind == "str" else t.c)

    def _namespace(self, sym: ir.Sym, call: ir.Namespace) -> None:
        """``{% set ns = namespace(a=x, ...) %}``: set once (in the
        template's text), its attributes C variables.  In a for or if a new
        namespace each time it is set: its attributes set again (a namespace
        is never a value: no older one is read after).  Of a symbol once
        (one set of C variables: the branches of an if too); another symbol
        of its name (a macro's expanded at each call, a for body's) a
        namespace of its own: C variables of its own, named name' (a
        growing string attribute of the name refused: see _append).  The
        symbol set again at the top level (outside any for or if: from
        there on, in the text's order, it is read as the new one) a new
        namespace too; elsewhere (an if's branches, a for: the C variables
        of either read after) not translated."""
        name = sym.name
        nested = len(self.frames) > 1 or bool(self.frames[0].branches)
        if sym in self.ns_syms and nested:
            raise TemplateUnsupported(f"namespace {name} set in more than one place")
        if call.bad:
            raise TemplateUnsupported(f"namespace {name} with arguments")
        for ns, key in sorted(self.accs):
            if nested and ns == name:  # (its parts written at the top level)
                raise TemplateUnsupported(f"growing namespace attribute {key} of a "
                                          "namespace in a for or if")
        self.ns_syms.add(sym)
        if name in self.ns:
            for ns, key in sorted(self.accs):  # (growing strings: of the name, see _append)
                if ns == name:
                    raise TemplateUnsupported(f"growing namespace attribute {key} of a "
                                              "namespace name set more than once")
            name = f"{name}'{len(self.ns)}"
            self.ns_names[name] = sym.name
        self.ns[name] = {}
        for key, value in call.attrs:
            self._new_attr(name, key, self._attr_value(name, key, value))
        self.vars[sym] = _T("ns", name)
        if nested:
            self.sure[sym] = False
        self._set_here(sym)

    def _new_attr(self, name: str, key: str, t: _T) -> None:
        """Attribute *key* of namespace *name* starts with *t*: a C
        variable, or the first part of a growing string."""
        if (name, key) in self.accs:
            if t.kind == "int":
                raise TemplateUnsupported(f"growing namespace attribute {key} "
                                          "starting with an int")
            if t.data is None:
                raise TemplateUnsupported(f"growing namespace attribute {key} "
                                          "starting other than with a string")
            if (name, key) in self.resets:  # (its start cleared where set again)
                self.ns[name][key] = _T("acc", f"{name}.{key}", parts=[])
                self._local_seg((name, key), [t])
                return
            self.ns[name][key] = _T("acc", f"{name}.{key}", parts=[t])
            return
        t = self._copied(t)
        if (self.ns_names.get(name, name), key) in self.ius and _undefined_or_int(t):
            # (set to undefined somewhere)
            t = self._as_iu(t)
        if t.kind == "cat":  # (not growing: a string)
            t = self._grown(t)
        self.ns[name][key] = var = self._attr_var(key, t.kind)
        self.emit(f"{var.c} = {t.c};")

    def _attr_value(self, name: str, key: str, e: ir.Expr) -> _T:
        """The value attribute *key* of namespace *name* is set to: of one
        maybe a list, a dict, a value of the tools (see translate) kind jv
        (a string one too, a ~ b joined), else a string (see expr)."""
        if (self.ns_names.get(name, name), key) not in self.jv_attrs or (name, key) in self.accs:
            return self.expr(e)
        t = self.jexpr(e)
        if t.kind == "cat":  # (a ~ b of strings: the string its value; grown
            # by itself + strings linear, see _grown; a variable's: see _joined)
            return _T("jv", self._joined(t) if t.c in self.parts else self._grown(t).c)
        return _T("jv", t.c) if t.kind == "str" else t

    def _attr_var(self, attr: str, kind: str) -> _T:
        ctypes = {"str": (f"struct {self.p}_v", "{0, 0, 0}"), "bool": ("bool", "false"),
                  "int": ("long", "0"), "iu": ("long", _UNDEF_INT),
                  "jv": (f"struct {self.p}_v", "{0, 0, 0}")}
        if kind not in ctypes:
            raise TemplateUnsupported(f"namespace attribute {attr} of {kind}")
        c = f"v{len(self.decls)}"
        ctype, zero = ctypes[kind]
        self.decls.append(f"{ctype} {c} = {zero};")
        return _T(kind, c)

    def _stmt_SetAttr(self, s: ir.SetAttr) -> None:
        """``{% set ns.a = x %}``: the attribute keeps its kind; an int not
        from the namespace itself (bounded as a count, see _add)."""
        if self._hoist(s.expr, lambda: self._stmt_SetAttr(s)):
            return
        ns = self._value(s.sym) if s.sym is not None else None
        if ns is None or ns.kind != "ns" or ns.c not in self.ns:
            raise TemplateUnsupported(f"set of an attribute of {s.name}, not a namespace")
        name, attr = ns.c, s.attr  # (of a macro's parameter: the namespace bound to it)
        attrs = self.ns[name]
        if self.bodies and (name, attr) in self.accs:  # (its parts: see _append)
            raise TemplateUnsupported(f"growing namespace attribute {attr} set in a macro "
                                      "or set block")
        if (name, attr) in self.accs and attr in attrs:
            if self._appends(name, attr, s.expr):
                self._append(name, attr, s.expr)
            else:
                self._reset(name, attr, s.expr)
            return
        if attr not in attrs:
            # Set after namespace(): outside any for (so is the namespace;
            # run once) it is set from here on; read before (translated
            # already) it is undefined, as in Jinja.  In an if: not on
            # every path, its C variable undefined where not set (a
            # string's, a value of the tools' from its start, an int's as
            # kind iu), read in another branch too.
            if len(self.frames) > 1:
                raise TemplateUnsupported(f"namespace attribute {attr} not in its "
                                          "namespace(), set in a for")
            if self._appends(name, attr, s.expr):
                raise TemplateUnsupported(f"namespace attribute {attr} read before it is set")
            t = self._attr_value(name, attr, s.expr)
            if self.frames[0].branches:
                if (name, attr) in self.accs:  # (its start a part, see _new_attr)
                    raise TemplateUnsupported(f"growing namespace attribute {attr} started "
                                              "in an if")
                if _undefined_or_int(t):
                    t = self._as_iu(t)
                elif t.kind not in ("str", "cat", "jv"):
                    raise TemplateUnsupported(f"namespace attribute {attr} of {t.kind} not "
                                              "in its namespace(), set in an if")
            self._new_attr(name, attr, t)
            return
        var = attrs[attr]
        t = self._copied(self._attr_value(name, attr, s.expr))
        if var.kind == "iu" and _undefined_or_int(t):
            t = self._as_iu(t)
        if var.kind == "str" and t.kind == "cat":  # (not growing, see translate: a new one)
            t = self._grown(t)
        if t.kind != var.kind:
            raise TemplateUnsupported(f"namespace attribute {attr} set to {var.kind} "
                                      f"and {t.kind}")
        self.emit(f"{var.c} = {t.c};")

    @staticmethod
    def _appends(name: str, attr: str, value: ir.Expr) -> bool:
        """*value* is ``name.attr + ...``."""
        ops = _operands(value) if _is_add(value) else []
        first = ops[0] if ops else None
        return (isinstance(first, ir.Getattr) and isinstance(first.obj, ir.Name)
                and (first.obj.sym.name, first.attr) == (name, attr))

    def _append(self, name: str, attr: str, value: ir.Expr) -> None:
        """``{% set ns.a = ns.a + x + ... %}``: a string that grows (kind
        acc).  At the top level (run once) its new parts go to an array; in
        a for over the messages to the columns of this statement of the
        current message, msgs[i].r[...] (owner: the caller's memory, as
        many as the messages), cleared before the loop."""
        key = (name, attr)
        if not self._appends(name, attr, value) or len(_operands(value)) < 2:
            raise TemplateUnsupported(f"growing namespace attribute {attr} set other than "
                                      "by appending")
        if self.depth > 1:
            raise TemplateUnsupported(f"growing namespace attribute {attr} in a nested for")
        parts = self._string_parts([self.expr(op) for op in _operands(value)[1:]])
        segs = self.segments.setdefault(key, [])
        if self.depth == 0:
            self._local_seg(key, parts)
            return
        # The parts evaluated first (one may read the string itself: its
        # value before the set), then stored.
        self.emit("{")
        temps = [f"a{k}" for k in range(len(parts))]
        for c, part in zip(temps, parts):
            self.emit(f"    struct {self.p}_v {c} = {part.c};")
        if self.item_segs is not None:  # (a for over a value of the tools)
            seg = self.item_segs[key]
            width = f"{_WIDTH}{id(seg)}\0"
            for c in temps:
                self.emit(f"    if ({seg[3]})")
                self.emit(f"        {seg[2]}p[i0 * {width} + {len(seg[1])}] = {c};")
                seg[1].append(len(seg[1]))
            self.emit("}")
            return
        cols = list(range(self.slots, self.slots + len(parts)))
        self.slots += len(parts)
        self.j = True  # clears the columns
        segs[-1][2].extend(cols)  # the loop's segment, from _stmt_For
        for col, c in zip(cols, temps):
            self.emit(f"    st->msgs[i0].r[{col}] = {c};")
        self.emit("}")

    def _local_seg(self, key: tuple[str, str], parts: list[_T]) -> None:
        """A segment of growing string *key*: *parts* (at the top level,
        run at most once) in a C array."""
        c = f"v{len(self.decls)}"
        self.decls.append(c)
        self.parts[c] = len(parts)
        self.segments.setdefault(key, []).append(("local", c, len(parts)))
        self.helpers.add("cat")
        new = self._array(_T("cat", "", parts=parts))
        self.emit(f"{self.p}_cat({c}, {len(parts)}, {new});")

    def _reset(self, name: str, attr: str, value: ir.Expr) -> None:
        """``{% set ns.a = x %}`` of a growing string (x a string): its
        value x from here on (its start a segment, see _new_attr): x a
        segment of its own (evaluated first), the parts of its segments
        before cleared.  In a for over the messages (at the top level) x
        its columns of the current message, like an append's; of the loop's
        segment the columns of the messages visited cleared (the current
        one's too: its appends before)."""
        key = (name, attr)
        in_for = self.depth == 1 and len(self.frames) == 2 and self.item_segs is None
        if (self.depth or len(self.frames) > 1) and not in_for:
            raise TemplateUnsupported(f"growing namespace attribute {attr} set in a for")
        t = self.expr(value)
        if in_for and t.kind in ("acc", "segs"):
            raise TemplateUnsupported(f"growing namespace attribute {attr} set to "
                                      "a growing string in a for")
        sure = self.values.get(value, TOP).kinds == {"str"}  # (a test narrowing it)
        if t.kind not in ("str", "cat", "acc", "segs") or t.kind == "str" and t.data is None \
                and not t.string and not sure:
            kind = t.kind if t.kind != "str" else "a value maybe not a string"
            raise TemplateUnsupported(f"growing namespace attribute {attr} set to {kind}")
        old = list(self.segments.get(key, []))
        if in_for:
            self._reset_in_for(key, old, self._string_parts([t]))
            return
        # (x first: it may read the string itself)
        self._local_seg(key, self._string_parts([t]))
        self._clear_segs(old)

    def _clear_segs(self, old: list, skip: tuple | None = None) -> None:
        """The parts of segments *old* (but *skip*) cleared: of a loop's
        (translated: its columns known) of every message."""
        empty = f'(struct {self.p}_v){{"", 0, 2}}'  # (a string: not undefined, see P_in_acc)
        cols = []
        for seg in old:
            if seg[0] == "local":
                for k in range(seg[2]):
                    self.emit(f"{seg[1]}[{k}] = {empty};")
            elif seg[0] == "items":
                self.emit(f"{seg[3]} = 0;")
            elif seg is not skip:
                cols += seg[2]
        if cols:
            self.j = True
            self.emit("for (j = 0; j < st->n; j++) {")
            for col in cols:
                self.emit(f"    st->msgs[j].r[{col}] = {empty};")
            self.emit("}")

    def _reset_in_for(self, key: tuple[str, str], old: list, parts: list[_T]) -> None:
        """The set of growing string *key* to *parts* in a for over the
        messages (see _reset): the parts in temporaries first (they may
        read the string), then cleared: the segments *old* but the loop's
        (at the first set in the loop: nothing appends to them in it), of
        the loop's the columns (all of them once translated) of the
        messages visited since its last set (the current one's too: its
        appends before); then the parts its new columns of the current
        message.  (Linear: each message's columns cleared at most twice.)"""
        p = self.p
        loop = next(seg for seg in old if seg[0] == "slots" and seg[1] == self.loop_id)
        rb = self.reset_rows.get((self.loop_id, key))
        if rb is None:  # the row (bound) of its last set; none yet: SIZE_MAX
            rb = self.reset_rows[(self.loop_id, key)] = f"v{len(self.decls)}"
            self.decls.append(f"size_t {rb} = (size_t)-1;")
        new = list(range(self.slots, self.slots + len(parts)))
        self.slots += len(parts)
        self.emit("{")
        self.indent += 1
        for col, part in zip(new, parts):  # (named by their column: unique)
            self.emit(f"struct {p}_v rs{col} = {part.c};")
        self.emit(f"if ({rb} == (size_t)-1) {{")
        self.indent += 1
        self._clear_segs(old, loop)
        # (a reversed loop: from the last message down; rb past the rows)
        self.emit(f"{rb} = {'st->n' if loop[3] else '0'};")
        self.indent -= 1
        self.emit("}")
        self.j = True
        self.helpers.add("clear_cols")
        self.markers[id(loop)] = loop
        if loop[3]:
            self.emit(f"{p}_clear_cols(st, i0, {rb}, {_COLS}{id(loop)}\0);")
            self.emit(f"{rb} = i0 + 1;")
        else:
            self.emit(f"{p}_clear_cols(st, {rb}, i0 + 1, {_COLS}{id(loop)}\0);")
            self.emit(f"{rb} = i0;")
        loop[2].extend(new)
        for col in new:
            self.emit(f"st->msgs[i0].r[{col}] = rs{col};")
        self.indent -= 1
        self.emit("}")

    def _init(self, init: str | None) -> None:
        """Insert *init* at the start of the scope (a for body: every
        iteration; a macro body translated in place: the call, after what
        the template set before it)."""
        # (the innermost: a macro body's, if as far down, called first in a for)
        frame = max([*self.body_frames[-1:], self.frames[-1]], key=lambda f: f.insert)
        if init:
            self.lines.insert(frame.insert, "    " * frame.indent + init)
            for f in self.frames + self.body_frames:  # later insertion points move down
                if f.insert > frame.insert:
                    f.insert += 1
            frame.insert += 1

    def _rope_over_value(self, sym: ir.Sym, outer: _T | None, t: _T) -> bool:
        """Whether *sym* (of a rope's name; *outer* the value it starts
        with, see _outer) starts with, holds or is set to a value not a
        string (a for's item, a parameter, a value of the tools, a
        message, ...): its parts would lose it, so it is set joined, a
        value (see _assign)."""
        var = self.vars.get(sym)
        if var is not None:
            return var.kind != "cat"
        return t.kind == "jv" or outer is not None and outer.kind not in ("str", "cat")

    def _assign_cat(self, sym: ir.Sym, t: _T, outer: _T | None) -> None:
        """Set a "cat" variable (an array of parts, as many as its longest
        value): the parts of *t*, the rest empty (*outer*: the value it
        starts with, see _outer)."""
        if t.kind not in ("str", "cat"):
            raise TemplateUnsupported(f"variable {sym.name} set to cat and {t.kind}")
        self.helpers.add("cat")
        var = self.vars.get(sym)
        if var is None:  # (another kind: set joined, see _rope_over_value)
            c = f"v{len(self.decls)}"
            self.decls.append(c)  # the size when all is translated
            self.parts[c] = 1
            var = self.vars[sym] = _T("cat", c)
            if len(self.frames) > 1 or self.bodies:  # per iteration (call): the outer
                # value, or undefined
                src = outer if outer is not None and outer.kind in ("str", "cat") else \
                    _T("str", f"(struct {self.p}_v){{0, 0, 0}}")
                self.parts[c] = len(src.pieces())
                self._init(f"{self.p}_cat({c}, sizeof {c} / sizeof {c}[0], "
                           f"{self._array(src)});")
        parts = t.pieces()
        self.parts[var.c] = max(self.parts[var.c], len(parts))
        self.emit(f"{self.p}_cat({var.c}, sizeof {var.c} / sizeof {var.c}[0], "
                  f"{self._array(t)});")
        self._set_here(sym)

    def _stmt_For(self, s: ir.For) -> None:
        # Rendering is serial by nature (rule 9): the template's control
        # flow depends on each message and appends to one output in order,
        # so there is no data-parallel form; its copies are countable loops.
        rev = _reversed(s.iter)
        if isinstance(s.iter, ir.Getitem) and s.iter.of_filter == "reverse":
            # x | reverse: as x[::-1] (see analyze); of undefined no items
            kinds = self.values.get(s.iter.obj, TOP).kinds
            if kinds == {"undefined"}:
                if self.values.get(s.iter.obj, TOP).err:  # (its evaluation's error)
                    self.emit(f"(void)({self.jexpr(s.iter.obj).c});")
                return
            if kinds == {"none"}:  # (Python's list(None): Jinja's error)
                self.emit(self._fail())
                return
            if not reversible(kinds):
                raise TemplateUnsupported("filter reverse of " + " and ".join(sorted(kinds)))
        if isinstance(s.iter, ir.Range):
            self._range_for(s, s.iter)
            return
        if isinstance(s.iter, ir.Method) and s.iter.name == "items" and not s.iter.args \
                and not s.iter.kwargs and s.unpack == 2:
            obj = self.jexpr(s.iter.obj)
            if obj.kind == "jv":  # an object's members
                self._json_for(s, obj, items=True)
                return
            if obj.kind == "str":  # (a string's, none's, undefined's attribute
                # items undefined, called: Jinja's error)
                self.emit(self._fail())
                return
        if isinstance(s.iter, ir.Filter) and s.iter.name == "dictsort" and s.unpack == 2:
            # Jinja's dictsort: a mapping's members sorted by key (see
            # P_jsnext); of anything else (also undefined) it fails
            if self.values.get(s.iter.operand, TOP).kinds <= _NOT_MAPPING:
                self.emit(self._fail())
                return
            obj = self.jexpr(s.iter.operand)
            if obj.kind != "jv":
                raise TemplateUnsupported(f"filter dictsort of {obj.kind}")
            self._json_for(s, obj, items=True, order=self._dictsort_order(s.iter))
            return
        if isinstance(s.iter, ir.Filter) and s.iter.name == "items" and not s.iter.args \
                and not s.iter.kwargs and s.unpack == 2:
            # Jinja's items filter: a mapping's members, as items(); of
            # undefined no items
            obj = self.jexpr(s.iter.operand)
            if obj.kind == "str" and obj.known == 0:  # undefined
                return
            if obj.kind == "str":  # a string's, none's: Jinja's error
                self.emit(f"if ({obj.c}.k)")
                self.emit(f"    {self._fail()}")
                return
            if obj.kind != "jv":
                raise TemplateUnsupported(f"filter items of {obj.kind}")
            self._json_for(s, obj, items="filter")
            return
        if self._generated_kind(s.iter) and any(isinstance(x, ir.Break) for x in ir.walk(s.body)):
            # (Jinja's stops at the break: a later item's error not raised;
            # the list: all built)
            raise TemplateUnsupported("for with break over a generator")
        filt = isinstance(s.iter, ir.Getitem) and s.iter.of_filter == "reverse"
        kinds = self.values.get(s.iter.obj, TOP).kinds if filt else frozenset()
        it = self.jexpr(s.iter.obj) if rev and isinstance(s.iter, ir.Getitem) \
            else self._viewed(s.iter)
        if filt and reversible(kinds) and kinds not in ({"msgs"}, {"strs"}) \
                and not kinds <= {"list", "slist"}:
            # Jinja's reversed of a value of the tools, a string: of Python's
            # list of it (an object's keys, a string's characters; of
            # undefined no items; else Python's error: see P_jlist) its
            # slice [::-1]
            it, rev = self._jreversed(it), False
        if it.kind == "strs" and rev:  # (a split's pieces reversed: see _expr_Getitem)
            it = _T("jv", "")
        if it.kind == "jv" and rev:  # (a list, an array reversed: its slice, P_jslice)
            it, rev = self._viewed(s.iter), False
        if it.kind == "jv" and not rev:
            self._json_for(s, it)
            return
        it = self._narrow(it)
        if it.kind in ("acc", "segs"):  # (a growing string: its string here, as Jinja's)
            it = self._copied(it)
        if rev and it.kind in ("str", "cat"):  # (a string reversed: its slice, P_jslice)
            it, rev = self._narrow(self._viewed(s.iter)), False
        if rev and it.kind != "msgs":
            raise TemplateUnsupported(f"for over [::-1] of {it.kind}")
        if it.kind == "str" and it.known == 0:  # undefined: no items, not translated
            return
        if it.kind == "str" and it.known == 1:  # none: not iterable, Jinja's error
            if not s.selected:  # (of a selection: no items)
                self.emit(self._fail())
            return
        if s.filtered:
            raise TemplateUnsupported("for with recursive")
        if s.tuple_target:
            raise TemplateUnsupported("for over a tuple")
        if it.kind == "str":
            self._str_for(s, it)
            return
        if it.kind == "strs":
            self._split_for(s, it)
            return
        if it.kind != "msgs":
            raise TemplateUnsupported(f"for over {it.kind}")
        i = f"i{self.depth}"
        start = f"s{self.depth}"
        if self.depth == 0:  # a segment per string it grows, before any read
            self.loop_id += 1
            for a in ir.walk(s.body):
                key = (a.name, a.attr) if isinstance(a, ir.SetAttr) else None
                if key in self.accs and not any(seg[0] == "slots" and seg[1] == self.loop_id
                                                for seg in self.segments.get(key, [])):
                    # (its columns read in the loop's order: of a reversed
                    # for from the last message down)
                    self.segments.setdefault(key, []).append(("slots", self.loop_id, [], rev))
        self.depth += 1
        self.loops = max(self.loops, self.depth)
        self.emit(f"{start} = {it.c};")
        n = "st->n"
        if it.end is not None:  # (after its start, of its variable: evaluated once)
            n = f"e{self.depth - 1}"
            self.eloops.add(self.depth - 1)
            self.emit(f"{n} = {it.end if it.to is None else self._to(start, it.to)};")
        self.counters[s] = {"i": i, "start": start, "n": n, "rev": rev, "msgs": True}
        if rev:  # from the last message down to start
            # (i + 1: past 0 i wraps to SIZE_MAX, i + 1 to 0)
            self._head(s, f"{i} = {n} - 1; {i} + 1 > {start}; {i}--", [])
        else:
            self._head(s, f"{i} = {start}; {i} < {n}; {i}++", [])
        self.frames.append(_Frame(len(self.lines), indent=self.indent + 1))
        self.block(s.body)
        self.frames.pop()
        del self.counters[s]
        self.depth -= 1
        self.emit("}")

    def _head(self, s: ir.For, header: str, setup: list[str]) -> None:
        """The header of for *s* (C: ``for (header) {``, then *setup* per
        item; its counters set).  Of a test: an item it does not pass
        skipped, p{d} the items passed (its loop.index); m{d} all of them
        (loop.length, last, revindex: counted before)."""
        d = self.depth - 1

        def open_() -> None:
            self.emit(f"for ({header}) {{")
            self.lines += ["    " * (self.indent + 1) + x for x in setup]

        if s.test is None:
            open_()
            return
        # (p{d} only of a body that reads its loop: else set, not used)
        counted = any(isinstance(a, ir.LoopVar) and a.loop is s for x in ir.walk(s.body)
                      for e in ir.stmt_exprs(x) for a in ir.exprs(e))
        if not counted:
            open_()
            self.indent += 1
            self.emit(f"if (!{self.truth(s.test)})")
            self.emit("    continue;")
            self.indent -= 1
            return
        self.ploops.add(d)
        loop = self.counters[s]
        loop.update(pos=f"(p{d} - 1)", rest=f"(m{d} - p{d})", len=f"m{d}")
        prev = loop.get("msgs", False) and any(  # (of the messages: the one passed last)
            isinstance(a, ir.Getattr) and isinstance(a.obj, ir.LoopVar) and a.obj.loop is s
            and a.attr == "previtem" for x in ir.walk(s.body) for e in ir.stmt_exprs(x)
            for a in ir.exprs(e))
        if prev:
            self.qloops.add(d)
            loop["prev"] = f"r{d}"
        if self._needs_length(s):  # (a pre-count: the test of each item, once before the loop)
            sets = {x.sym for x in ir.walk(s.body) if isinstance(x, ir.SetAttr)}
            if any(isinstance(x, ir.Name) and x.sym in sets for x in ir.exprs(s.test)):
                raise TemplateUnsupported("for with a test of what its body sets")
            breaks = any(isinstance(x, ir.Break) for x in ir.walk(s.body))
            if breaks and self.values.get(s.test, TOP).err:
                raise TemplateUnsupported("for with a test that may fail and a break")
            self.mloops.add(d)
            # (the scratch the tests take, their decoded strings, freed
            # after the count: both ends, as P_jsnext)
            self.emit(f"m{d} = 0, mn{d} = o.sn, mc{d} = o.sc;")
            open_()
            self.indent += 1
            self.emit(f"if ({_cond(self.truth(s.test))})")
            self.emit(f"    m{d}++;")
            self.indent -= 1
            self.emit("}")
            self.emit(f"o.sn = mn{d}, o.sc = mc{d};")
        self.emit(f"p{d} = 0;")
        if prev:
            self.emit(f"q{d} = st->n;")
        open_()
        self.indent += 1
        self.emit(f"if (!{self.truth(s.test)})")
        self.emit("    continue;")
        self.emit(f"p{d}++;")
        if prev:  # (r: the item passed before this one, q: this one)
            self.emit(f"r{d} = q{d};")
            self.emit(f"q{d} = {loop['i']};")
        self.indent -= 1

    @staticmethod
    def _needs_length(s: ir.For) -> bool:
        """Whether for *s*'s body reads its loop other than by index,
        index0, first (the count of its items, ahead)."""
        uses = fine = 0
        for x in ir.walk(s.body):
            for e in ir.stmt_exprs(x):
                for a in ir.exprs(e):
                    uses += isinstance(a, ir.LoopVar) and a.loop is s
                    fine += isinstance(a, ir.Getattr) and isinstance(a.obj, ir.LoopVar) \
                        and a.obj.loop is s and a.attr in ("index", "index0", "first", "previtem")
        return uses > fine

    def _str_for(self, s: ir.For, it: _T) -> None:
        """A for over a string's characters (code points; see
        :func:`P_chars`): per depth d the string f{d}, its count s{d}, the
        character t{d} at c{d} (none: Jinja's error, undefined: no items)."""
        p = self.p
        for a in ir.walk(s.body):
            if isinstance(a, ir.SetAttr) and (a.name, a.attr) in self.accs:
                raise TemplateUnsupported("a growing string in a for over a string")
        d = self.depth
        self.depth += 1
        self.loops = max(self.loops, self.depth)
        self.jloops.add(d)  # (its C variables those of a for over the tools)
        self.helpers |= {"chars", "char1"}
        self.emit(f"f{d} = {it.c};")
        # (of a selection: of none no items, as Jinja's select)
        none = f"f{d}.k == 1 ? 0 : " if s.selected else ""
        self.emit(f"s{d} = {none}{p}_chars(&o, f{d});")
        self.counters[s] = {"i": f"i{d}", "start": "0", "n": f"s{d}", "rev": False,
                            "char": f"t{d}"}
        self._head(s, f"i{d} = 0, c{d} = f{d}.p; i{d} < s{d}; i{d}++, c{d} += t{d}.n",
                   [f"t{d} = {p}_char1(c{d}, f{d}.p + f{d}.n);"])
        self.frames.append(_Frame(len(self.lines), indent=self.indent + 1))
        self.block(s.body)
        self.frames.pop()
        del self.counters[s]
        self.depth -= 1
        self.emit("}")

    def _split_for(self, s: ir.For, it: _T) -> None:
        """A for over a split's pieces (kind strs; see :func:`P_nsplit`):
        per depth d the string f{d}, its count of pieces s{d}, piece i{d}
        t{d} at c{d} (see :func:`P_piece`; of none, undefined Jinja's
        error)."""
        p = self.p
        for a in ir.walk(s.body):
            if isinstance(a, ir.SetAttr) and (a.name, a.attr) in self.accs:
                raise TemplateUnsupported("a growing string in a for over a split")
        assert it.sep is not None
        sep = f"{c_string(it.sep)}, {len(it.sep)}"
        d = self.depth
        self.depth += 1
        self.loops = max(self.loops, self.depth)
        self.jloops.add(d)  # (its C variables those of a for over the tools)
        self.emit(f"f{d} = {it.c};")
        if it.part:  # of partition, rpartition: piece i{d} of three (see P_part)
            self.helpers |= {"npart", "part"}
            self.emit(f"s{d} = {p}_npart(&o, f{d});")
            last = "true" if it.part == 2 else "false"
            pre = f"t{d} = {p}_part(&o, f{d}, {sep}, (long)i{d}, {last});"
            step = f"(void)c{d}, (void)t{d}"  # (c{d} not used; t{d} maybe not by the body)
        elif it.keep is not None:  # of splitlines: line i{d} from c{d} on (P_lpiece)
            self.helpers |= {"nlines", "lpiece"}
            self.emit(f"s{d} = {p}_nlines(&o, f{d});")
            keep = "true" if it.keep else "false"
            step = f"c{d} = {p}_lafter(t{d}.p + t{d}.n, f{d}.p + f{d}.n, {keep})"
            pre = f"t{d} = {p}_lpiece(c{d}, f{d}.p + f{d}.n, {keep});"
        elif it.rev:  # of rsplit: piece i{d} found from the right (see P_rsplit)
            # Serial (rule 9): the separators found right to left depend on
            # those right of them; piece i{d} by its index, not from the
            # piece before.
            if it.sep == b"":
                self.helpers |= {"nwsplit", "wsplit", "rwsplit"}
                self.emit(f"s{d} = {p}_nwsplit(&o, f{d}, {it.msplit}L);")
                pre = f"t{d} = {p}_rwsplit(&o, f{d}, (long)i{d}, {it.msplit}L);"
            else:
                self.helpers |= {"nsplit", "rsplit"}
                self.emit(f"s{d} = {p}_nsplit(&o, f{d}, {sep}, {it.msplit}L);")
                pre = f"t{d} = {p}_rsplit(&o, f{d}, {sep}, (long)i{d}, {it.msplit}L);"
            step = f"(void)c{d}, (void)t{d}"  # (c{d} not used; t{d} maybe not by the body)
        elif it.sep == b"":  # of whitespace: piece i{d} from c{d} on (P_wpiece)
            self.helpers |= {"nwsplit", "wpiece"}
            self.emit(f"s{d} = {p}_nwsplit(&o, f{d}, {it.msplit}L);")
            last = "false" if it.msplit < 0 else f"i{d} == {it.msplit}"
            step = f"c{d} = t{d}.p + t{d}.n"
            pre = f"t{d} = {p}_wpiece(c{d}, f{d}.p + f{d}.n, {last});"
        else:
            self.helpers |= {"nsplit", "piece"}
            self.emit(f"s{d} = {p}_nsplit(&o, f{d}, {sep}, {it.msplit}L);")
            # (past the last: c{d} kept)
            step = f"c{d} += i{d} < s{d} ? t{d}.n + {len(it.sep)} : 0"
            pre = f"t{d} = {p}_piece(c{d}, f{d}.p + f{d}.n, {sep}, i{d} + 1 == s{d});"
        self.counters[s] = {"i": f"i{d}", "start": "0", "n": f"s{d}", "rev": False,
                            "char": f"t{d}"}
        self._head(s, f"i{d} = 0, c{d} = f{d}.p; i{d} < s{d}; i{d}++, {step}", [pre])
        self.frames.append(_Frame(len(self.lines), indent=self.indent + 1))
        self.block(s.body)
        self.frames.pop()
        del self.counters[s]
        self.depth -= 1
        self.emit("}")

    def _dictsort_order(self, f: ir.Filter) -> tuple[bool, bool]:
        """Of ``dictsort(case_sensitive=False, by='key', reverse=False)``
        (constants; by the key only): (case_sensitive, reverse)."""
        names = ("case_sensitive", "by", "reverse")
        if len(f.args) > len(names) or set(f.kwargs) - set(names) \
                or set(f.kwargs) & set(names[:len(f.args)]):
            raise TemplateUnsupported("filter dictsort of other arguments")
        given = dict(zip(names, f.args)) | f.kwargs
        options = {"case_sensitive": False, "by": "key", "reverse": False}
        for name, x in given.items():
            v = self.values.get(x, TOP)
            if not v.exact() or v.err:
                raise TemplateUnsupported(f"filter dictsort with {name} not a constant")
            options[name] = v.value
        if options["by"] != "key":
            raise TemplateUnsupported("filter dictsort by other than the key")
        return bool(options["case_sensitive"]), bool(options["reverse"])

    def _jreversed(self, it: _T) -> _T:
        """Jinja's reversed of *it* (a value of the tools, a string): of
        Python's list of it (an object's keys, a string's characters; of
        undefined no items; else Python's error: see P_jlist) its slice
        [::-1], in scratch."""
        it = self._one(it)  # (a + b of strings: one, in scratch)
        if it.kind not in ("jv", "str"):
            raise TemplateUnsupported(f"filter reverse of {it.kind}")
        self.helpers |= {"jlist", "jslice"}
        p = self.p
        return _T("jv", f"{p}_jslice(&o, {p}_jlist(&o, {it.c}), 0L, 0, 0L, 0, -1L, 1)")

    def _json_for(self, s: ir.For, it: _T, items: bool | str = False,
                  order: tuple[bool, bool] | None = None) -> None:
        """A for over a value of the tools: an array's elements, an
        object's keys, a string's characters (see :func:`P_jfor`); per depth d its item t{d}, the
        container f{d}, the item's text c{d}.  *items*: over ``it.items()``
        (``for k, v``): an object's members, the key t{d}, the value read at
        c{d} (see :func:`P_jitems`); "filter": over ``it | items`` (of
        undefined no members).  *order*: of dictsort (case_sensitive,
        reverse), the members in its order (see :func:`P_jsnext`)."""
        p = self.p
        if s.filtered or s.tuple_target and not items and not s.unpack:
            raise TemplateUnsupported("for over a value of the tools recursive "
                                      "or of a tuple not of names")
        unpack = s.unpack if s.tuple_target and not items else 0
        grown = list(dict.fromkeys((a.name, a.attr) for a in ir.walk(s.body)
                                   if isinstance(a, ir.SetAttr) and (a.name, a.attr) in self.accs))
        if grown and self.depth:
            raise TemplateUnsupported("a growing string in a for over the tools in a for")
        d = self.depth
        self.depth += 1
        self.loops = max(self.loops, self.depth)
        self.jloops.add(d)
        self.helpers |= {"jitems", "jmember"} if items else {"jfor"}
        self.helpers |= {"jnext", "jitem", "jfirst"}
        self.emit(f"f{d} = {it.c};")
        count = f"{p}_{'jitems' if items else 'jfor'}(&o, f{d})"
        if items == "filter":  # (undefined: kind 0)
            count = f"f{d}.k ? {count} : 0"
        elif s.selected:  # of a falsy value no items (Jinja's select)
            self.helpers.add("jtrue")
            count = f"{p}_jtrue(f{d}) ? {count} : 0"
        self.emit(f"s{d} = {count};")
        outer_segs = self.item_segs  # (of an outer for: kept past an inner one)
        if grown:
            self.item_segs = {key: self._items(key, f"s{d}") for key in grown}
        self.counters[s] = {"i": f"i{d}", "start": "0", "n": f"s{d}", "rev": False,
                            "item": f"t{d}"}
        if items:
            self.counters[s]["member"] = f"{p}_jmember(&o, f{d}, c{d})"
        # loop.previtem / nextitem (an array's elements, a string's
        # characters; not of a for ... if): the item before (u{d}: t{d} kept
        # from the iteration before) / after (w{d}: once per item, an
        # object's key in scratch), at the first / last undefined.
        reads = {a.attr for x in ir.walk(s.body) for e in ir.stmt_exprs(x) for a in ir.exprs(e)
                 if isinstance(a, ir.Getattr) and isinstance(a.obj, ir.LoopVar)
                 and a.obj.loop is s and a.attr in ("previtem", "nextitem")}
        if unpack and reads:  # (its item: a tuple literal's not a list's repr)
            raise TemplateUnsupported("loop.previtem, nextitem of a for unpacking its items")
        setup = []
        if not items and order is None and s.test is None:
            undef = f"(struct {p}_v){{0, 0, 0}}"
            self.counters[s]["jprev"] = {}
            if "previtem" in reads:
                self.uloops.add(d)
                self.counters[s]["jprev"]["previtem"] = f"u{d}"
                setup.append(f"u{d} = i{d} ? t{d} : {undef};")
            if "nextitem" in reads:
                self.wloops.add(d)
                self.counters[s]["jprev"]["nextitem"] = f"w{d}"
                setup.append(f"w{d} = i{d} + 1 < s{d} ? {p}_jitem(&o, f{d}, {p}_jnext(f{d}, c{d}))"
                             f" : {undef};")
        if order is None:
            first, next_ = f"{p}_jfirst(f{d})", f"{p}_jnext(f{d}, c{d})"
        else:
            self.helpers.add("jsnext")
            cs, rev = ("true" if x else "false" for x in order)
            first = f"{p}_jsnext(&o, f{d}, s{d}, 0, {cs}, {rev})"
            next_ = f"(i{d} < s{d} ? {p}_jsnext(&o, f{d}, s{d}, c{d}, {cs}, {rev}) : 0)"
        unpacked = []
        if unpack:  # (Python's: of an item with another count of elements, not
            # iterable, the error; before its test)
            self.helpers.add("junpack")
            self.counters[s]["unpack"] = unpack
            unpacked = [f"if ({p}_jfor(&o, t{d}) != {unpack} || o.err)",
                        f"    {self._fail()}"]
        self._head(s, f"i{d} = 0, c{d} = s{d} ? {first} : 0; "
                      f"i{d} < s{d}; i{d}++, c{d} = {next_}",
                   [*setup, f"t{d} = {p}_jitem(&o, f{d}, c{d});",
                    f"(void)t{d};", *unpacked])  # (maybe not read)
        self.frames.append(_Frame(len(self.lines), indent=self.indent + 1))
        self.block(s.body)
        self.frames.pop()
        self.item_segs = outer_segs
        del self.counters[s]
        self.depth -= 1
        self.emit("}")

    def _items(self, key: tuple[str, str], n: str) -> tuple:
        """A segment of growing string *key* appended in a for over a value
        of the tools (its *n* items; the loop at the top level, run at most
        once): an array in scratch of the parts per item (its columns:
        known once the loop is translated, a marker), cleared; its count
        0 where scratch is too small (the render returns (size_t)-1) or
        the loop did not run."""
        p = self.p
        a, m = f"v{len(self.decls)}", f"v{len(self.decls) + 1}"
        self.decls += [f"struct {p}_v {a}[1] = {{{{0, 0, 0}}}}, *{a}p = {a};",
                       f"size_t {m} = 0;"]
        self.helpers.add("valloc")
        self.j = True
        seg = ("items", [], a, m)
        width = f"{_WIDTH}{id(seg)}\0"
        self.markers[id(seg)] = seg
        self.emit(f"if ({n} <= (size_t)-1 / {width}"
                  f" && ({a}p = {p}_valloc(&o, {n} * {width})) != NULL) {{")
        self.emit(f"    {m} = {n} * {width};")
        self.emit(f"    for (j = 0; j < {m}; j++)")
        self.emit(f"        {a}p[j] = (struct {p}_v){{0, 0, 0}};")
        self.emit("} else {  /* (too many parts for size_t: as scratch too small) */")
        self.emit(f"    {a}p = {a};")
        self.emit(f"    if ({n} != 0)")
        self.emit("        o.n = (size_t)-1;")
        self.emit("}")
        self.segments.setdefault(key, []).append(seg)
        return seg

    def _expr_Range(self, e: ir.Range) -> _T:
        """range(...) where only its items are taken (see lower._seq; a
        for's: _range_for): Python's list of its ints (its arguments as of
        _range_for), in scratch (P_jrange); Jinja's range object (see
        ir.Range) not translated."""
        if e.value:
            raise TemplateUnsupported("range as a value (Jinja's range object: its repr, ==)")
        args = [self._int(self._jint(self.jexpr(a)), a) for a in e.args]
        if any(t.kind != "int" for t in args):
            raise TemplateUnsupported(f"range of {', '.join(t.kind for t in args)}")
        step = 1 if len(args) < 3 else self.values.get(e.args[2], TOP).value
        if not isinstance(step, int):  # (as the analysis: a constant)
            raise TemplateUnsupported("range of a step not known")
        start, stop = ("0L", args[0].c) if len(args) == 1 else (args[0].c, args[1].c)
        self.helpers.add("jrange")
        return _T("jv", f"{self.p}_jrange(&o, {start}, {stop}, {int(step)}L)")

    def _range_for(self, s: ir.For, r: ir.Range) -> None:
        """A for over range(...) (its arguments ints: see P_jint of a value
        of the tools): per depth d the count s{d} (see P_range) and the
        start b{d}; item i is b{d} + i * step in unsigned arithmetic (C's,
        modulo; the item itself lies between start and stop: a long)."""
        if s.filtered or s.tuple_target:
            raise TemplateUnsupported("for over a range recursive or of a tuple")
        for a in ir.walk(s.body):
            if isinstance(a, ir.SetAttr) and (a.name, a.attr) in self.accs:
                raise TemplateUnsupported("a growing string in a for over a range")
        args = [self._int(self._jint(self.jexpr(a)), a) for a in r.args]
        if any(t.kind != "int" for t in args):
            raise TemplateUnsupported(f"range of {', '.join(t.kind for t in args)}")
        step = 1 if len(args) < 3 else self.values.get(r.args[2], TOP).value
        if not isinstance(step, int):  # (as the analysis: a constant)
            raise TemplateUnsupported("range of a step not known")
        step = int(step)  # (of a bool: 1 / 0)
        start, stop = ("0L", args[0].c) if len(args) == 1 else (args[0].c, args[1].c)
        d = self.depth
        self.depth += 1
        self.loops = max(self.loops, self.depth)
        self.rloops.add(d)
        self.helpers.add("range")
        self.emit(f"b{d} = {start};")
        self.emit(f"s{d} = {self.p}_range(&o, b{d}, {stop}, {step}L);")
        item = f"(long)((unsigned long)b{d} + (unsigned long)i{d} * (unsigned long){step}L)"
        self.counters[s] = {"i": f"i{d}", "start": "0", "n": f"s{d}", "rev": False, "int": item}
        self._head(s, f"i{d} = 0; i{d} < s{d}; i{d}++", [])
        self.frames.append(_Frame(len(self.lines), indent=self.indent + 1))
        self.block(s.body)
        self.frames.pop()
        del self.counters[s]
        self.depth -= 1
        self.emit("}")

    def _stmt_Break(self, s: ir.Break) -> None:
        self.emit("break;")

    def _stmt_Continue(self, s: ir.Continue) -> None:
        self.emit("continue;")

    # --- the C code ----------------------------------------------------

    def translate(self, stmts: list[ir.Stmt]) -> str:
        sets = [s for s in ir.walk(stmts) if isinstance(s, ir.Set)]
        # A variable set to a + b of strings somewhere (or a conditional
        # of such) is a "cat" (its
        # kinds from the analysis), or set to such a variable.
        while True:
            more = {s.sym.name for s in sets
                    if _has_add(s.expr) and self.values.get(s.expr) is not None
                    and self.values[s.expr].kinds != {"int"}
                    and not _listy(self.values[s.expr].kinds)
                    or isinstance(s.expr, ir.Name) and s.expr.sym.name in self.ropes}
            if more <= self.ropes:
                break
            self.ropes |= more
        lists = {(s.sym.name, key) for s in sets if isinstance(s.expr, ir.Namespace)
                 for key, value in s.expr.attrs if isinstance(value, ir.List)}
        # A namespace attribute set to a list, a dict, a value of the tools
        # somewhere (in a macro's body too): kind jv (its every value).
        deep = list(ir.walk_deep(stmts))
        # The operand of a filter (but its count, first, last: see _piece),
        # of str.join: of a split (kind strs) a list of its pieces.
        uses = [a for s in deep for x in ir.stmt_exprs(s) for a in ir.exprs(x)
                if isinstance(a, ir.Filter) and a.name not in _OF_PIECES
                or isinstance(a, ir.Method) and a.name == "join" and a.args]
        self.listed = {id(a.operand) if isinstance(a, ir.Filter) else id(a.args[0])
                       for a in uses}
        # The right operand of in, not in (of a tuple as of a list): see
        # _contains.
        inside = {id(r) for s in deep for x in ir.stmt_exprs(s) for a in ir.exprs(x)
                  if isinstance(a, ir.Compare) for op, r in a.ops if op in ("in", "notin")}
        self.untupled = {id(a.operand) if isinstance(a, ir.Filter) else id(a.args[0])
                         for a in uses if not isinstance(a, ir.Filter) or a.name in _UNTUPLED}
        self.untupled |= {id(s.iter) for s in deep if isinstance(s, ir.For)}  # (iterated)
        self.untupled |= inside
        self.untupled |= {id(a.obj) for s in deep for x in ir.stmt_exprs(s)  # (an item of it)
                          for a in ir.exprs(x) if isinstance(a, ir.Getitem)
                          and (a.of_filter in ("first", "last")
                               or not a.of_filter and not isinstance(a.key, ir.Slice))}
        self.jv_attrs = {(s.sym.name, key) for s in deep
                         if isinstance(s, ir.Set) and isinstance(s.expr, ir.Namespace)
                         for key, value in s.expr.attrs if self._dynamic(value)}
        self.jv_attrs |= {(_bound_name(s), s.attr) for s in deep
                          if isinstance(s, ir.SetAttr) and self._dynamic(s.expr)}
        # A variable set to a message and to none (also by one conditional;
        # its value before its first set its outer symbol's): kind msgn
        # (its every value).
        own: dict[ir.Sym, set[str]] = {}
        for s in sets:
            own.setdefault(s.sym, set()).update(self.values.get(s.expr, TOP).kinds)

        def sym_kinds(sym: ir.Sym | None) -> set[str]:
            return set() if sym is None else own.get(sym, set()) | sym_kinds(sym.outer)
        self.msgn_syms = {sym for sym in own
                          if {"msg", "none"} <= sym_kinds(sym) <= {"msg", "none", "undefined"}}
        for s in ir.walk(stmts):
            if isinstance(s, ir.SetAttr) and self._appends(s.name, s.attr, s.expr) \
                    and self.values.get(s.expr, TOP).kinds != {"int"} \
                    and not _listy(self.values.get(s.expr, TOP).kinds) \
                    and (s.name, s.attr) not in lists \
                    and not any(isinstance(x, ir.List) for x in _operands(s.expr)):  # a string
                self.accs.add((s.name, s.attr))
            if isinstance(s, (ir.Set, ir.SetAttr)):  # maybe set to undefined (an int's: iu)
                kinds = self.values.get(s.expr, TOP).kinds
                if "undefined" in kinds and kinds <= {"int", "undefined"}:
                    if isinstance(s, ir.Set):
                        self._iu_sym(s.sym)
                    else:
                        self.ius.add((s.name, s.attr))
            for x in ir.stmt_exprs(s):  # an int read where it may be unset (undefined): iu
                for a in ir.exprs(x):  # (not analysed, TOP: maybe so; a set of an int decides)
                    kinds = self.values.get(a, TOP).kinds
                    if isinstance(a, ir.Name) and kinds in ({"int", "undefined"}, TOP.kinds):
                        self._iu_sym(a.sym)
        self._ended(stmts)
        self.resets = {(s.name, s.attr) for s in ir.walk(stmts) if isinstance(s, ir.SetAttr)
                       and (s.name, s.attr) in self.accs
                       and not self._appends(s.name, s.attr, s.expr)}
        for s in stmts:
            self.stmt(s)
        return self._source()

    def _ended(self, stmts: list[ir.Stmt]) -> None:
        """The symbols a set may bind to a slice of the messages with an end
        (one of a stop; a variable of one), and those of their names in the
        enclosing scopes (their value before the set is theirs): a C
        variable of the end too (see _assign)."""
        sets = [s for s in ir.walk(stmts) if isinstance(s, ir.Set)]
        while True:
            more = {s.sym for s in sets if s.sym not in self.ended and any(
                isinstance(a, ir.Slice) and a.stop is not None
                or isinstance(a, ir.Name) and a.sym in self.ended for a in ir.exprs(s.expr))}
            if not more:
                return
            for sym in more:
                while sym is not None:
                    self.ended.add(sym)
                    sym = sym.outer

    def _iu_sym(self, sym: ir.Sym | None) -> None:
        """*sym* an int maybe undefined (iu), and the symbols of its name in
        the enclosing scopes (its value before its set is theirs)."""
        while sym is not None:
            self.iu_syms.add(sym)
            sym = sym.outer

    def _dynamic(self, e: ir.Expr) -> bool:
        """*e* (reached) may be a list, a dict, a value of the tools."""
        v = self.values.get(e)
        return v is not None and bool(v.kinds & {"slist", "list", "json"})

    def _decls(self) -> list[str]:
        """The C declarations of the render's (a function's) variables."""
        p = self.p
        decls = [f"    size_t {', '.join(f'i{d}, s{d}' for d in range(self.loops))};"
                 ] if self.loops else []
        counts = [f"p{d}" for d in sorted(self.ploops)]
        counts += [f"m{d}, mn{d}, mc{d}" for d in sorted(self.mloops)]
        counts += [f"q{d}, r{d}" for d in sorted(self.qloops)]
        counts += [f"e{d}" for d in sorted(self.eloops)]
        if counts:
            decls.append(f"    size_t {', '.join(counts)};")
        if self.rloops:
            decls.append(f"    long {', '.join(f'b{d}' for d in sorted(self.rloops))};")
        if self.j:
            decls.append("    size_t j;")
        for d in sorted(self.jloops):
            decls.append(f"    const char *c{d};")
            decls.append(f"    struct {p}_v f{d}, t{d}{f', u{d}' if d in self.uloops else ''}"
                         f"{f', w{d}' if d in self.wloops else ''};")
        if self.tools:
            decls.append(f"    struct {p}_v tv;")
        decls += [f"    struct {p}_v {d}[{self.parts[d]}] = {{{{0, 0, 0}}}};" if d in self.parts
                  else f"    {d}" for d in self.decls if d]
        return decls

    def _lines(self) -> list[str]:
        """The render's (a function's) statements, its reads of segments
        in place."""
        p = self.p

        def seg_cols(m: re.Match) -> str:  # a segment's columns: their count, the array
            c = self.markers[int(m.group(1))][2]
            return f"{len(c)}, (const int[]){{{', '.join(map(str, c or [0]))}}}"

        def width(m: re.Match) -> str:  # a segment's parts per item (none: 1)
            return str(len(self.markers[int(m.group(1))][1]) or 1)

        lines = []
        for line in self.lines:
            line = re.sub(re.escape(_COLS) + r"(\d+)\0", seg_cols, line)
            line = re.sub(re.escape(_WIDTH) + r"(\d+)\0", width, line)
            pad, _, mark = line.partition(_SEG)
            if not mark:
                lines.append(line)
                continue
            _, _, cols, rev = self.markers[int(mark)]
            if cols:
                head = "for (j = st->n; j-- > 0;) {" if rev else "for (j = 0; j < st->n; j++) {"
                lines += [pad + head] + [
                    f"{pad}    {p}_put_v(&o, st->msgs[j].r[{c}]);" for c in cols] + [pad + "}"]
        return lines

    def _source(self) -> str:
        if self.fn is not None:
            return self._fn_source()
        p = self.p
        decls, lines = self._decls(), self._lines()
        # The columns are cleared first: a loop that appends runs at most
        # once (at the top level), maybe not at all.
        clear = ["    for (j = 0; j < st->n; j++) {"] + [
            f"        st->msgs[j].r[{c}] = (struct {p}_v){{0, 0, 0}};"
            for c in range(self.slots)] + ["    }"] if self.slots else []
        start = ["    o.p = out;", "    o.cap = cap;", "    o.n = 0;", "    o.err = false;",
                 "    o.sp = st->text + st->used;", "    o.sc = st->cap - st->used;",
                 "    o.sn = 0;", "    o.lit = 0;", "    (void)st;",
                 "    (void)add_generation_prompt;", "    (void)date;"]
        if self.tools:  # (invalid JSON: a render error)
            self.helpers.add("jtools")
            start += [f"    tv = {p}_jtools(&o, tools, tools_len);",
                      "    if (o.err)", f"        return {p.upper()}_CHAT_ERROR;",
                      "    (void)tv;"]  # (set over before every read: not read)
        elif self.no_tools is not None:  # the tools refused: rendering with them fails
            why = self.no_tools.replace("*/", "* /")
            start += [f"    /* tools not translated: {why} */",
                      "    if (tools)", f"        return {p.upper()}_CHAT_ERROR;",
                      "    (void)tools_len;"]
        else:  # the template reads none
            start += ["    (void)tools;", "    (void)tools_len;"]
        if self.refused:  # a refused JSON field set: rendering fails
            why = (self.why or "").replace("*/", "* /")
            start += [f"    /* {', '.join(self.refused)} not translated: {why} */",
                      f"    if ({p}_jrefused(st, {len(self.fields)}, "
                      f"{len(self.fields) + len(self.refused)}))",
                      f"        return {p.upper()}_CHAT_ERROR;"]
            self.helpers.add("jrefused")
        jf = [str(i) for i, f in enumerate(self.fields) if f in runtime.JSON_FIELDS]
        if jf:  # chat_set_json's text checked (invalid: a render error)
            self.helpers.add("jmsgs")
            start += [f"    {p}_jmsgs(st, &o, (const int[]){{{', '.join(jf)}}}, {len(jf)});",
                      "    if (o.err)", f"        return {p.upper()}_CHAT_ERROR;"]
        body = "\n".join(decls + clear + start  # (void): set, not read
                         + [f"    (void)v{i};" for i, d in enumerate(self.decls) if d]
                         + lines)
        uses = self.uses | ({"tools"} if self.tools else set()) \
            | ({"tools_refused"} if not self.tools and self.no_tools is not None else set())
        return runtime.api(p, self.helpers, self.slots, body, self.fields, uses, self.refused,
                           self._functions(body))

    def _functions(self, body: str) -> str:
        """The C of the macro functions the render (*body*) calls, directly
        or through one another (one translated, then dropped: not), their
        prototypes first."""
        kept: list[tuple[str, str]] = []
        text = body
        while True:
            more = [f for f in self.functions.values()
                    if f not in kept and re.search(rf"\b{f[0]}\b", text)]
            if not more:
                break
            kept += more
            text += "".join(t for _, t in more)
        p = self.p
        protos = "".join(f"static int {name}(struct {p}_out *po, struct {p}_chat *st, "
                         f"const struct {p}_v *a, int d);\n" for name, _ in kept)
        return "\n" + protos + "".join(t for _, t in kept) if kept else ""

    def _fn_source(self) -> str:
        """The C function of the macro self.fn: its output written to *po
        (at depth d: 64 the error flag), its parameters a[], a value as of
        the tools.  Of the render it reads the messages only (st)."""
        assert self.fn is not None
        p, name = self.p, self.fn.name
        if self.tools or self.uses or self.slots:
            what = ("the tools" if self.tools else "the date" if "date" in self.uses
                    else "add_generation_prompt" if self.uses else "a growing string")
            raise TemplateUnsupported(f"{_named(name)} reading {what}")
        lines = ([f"static int {self.functions[self.fn][0]}(struct {p}_out *po, "
                  f"struct {p}_chat *st, const struct {p}_v *a, int d)", "{",
                  f"    struct {p}_out o = *po;"] + self._decls()
                 + ["    (void)st;", "    (void)a;", "    if (d >= 64)",
                    "        return (po->err = true);"]
                 + [f"    (void)v{i};" for i, d in enumerate(self.decls) if d]
                 + self._lines() + ["    *po = o;", "    return 0;", "}", ""])
        return "\n".join(lines)


def emit(prefix: str, stmts: list[ir.Stmt], values: Values, fields: tuple[str, ...],
         no_tools: str | None = None, refused: tuple[str, ...] = (),
         why: str | None = None, mixed: frozenset[str] = frozenset()) -> str:
    """The C chat API of prefix *prefix* rendering the template *stmts*
    (*values*: of its expressions, from the analysis; *fields*: of a
    message, those the C API sets, as analyzed; *refused*: the JSON fields
    the template reads where that is not translated, *why*; a message with
    one set fails the render).  Raises
    :class:`TemplateUnsupported`.  A variable is a rope (its value an
    array of parts) where set to ``a + b`` (seen before translating) or to
    another value translated as parts (found translating: translated again,
    a fixpoint: at most once per variable)."""
    ropes: set[str] = set()
    while True:
        try:
            c = _Compiler(prefix, values, ropes, fields)
            c.no_tools = no_tools
            c.refused, c.why = refused, why
            c.mixed = mixed  # (the analysis's: see mixed_names)
            return c.translate(stmts)
        except _Rope as r:
            if r.name in ropes:  # not a fixpoint: a defect, refused all the same
                raise TemplateUnsupported(f"set of cat: {r.name}") from None
            ropes.add(r.name)

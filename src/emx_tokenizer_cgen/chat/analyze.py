"""Abstract interpretation of the IR over :mod:`.domain`: the value every
reached expression may have, flow-sensitive.

The state is an environment: the value of each symbol set so far and of
each namespace attribute.  ``if`` joins its branches (only those its test
does not rule out: a branch not taken is not analyzed, its expressions get
no value); ``for`` runs its body to a fixpoint, each iteration with fresh
body symbols (Jinja's scoping: only namespace attributes carry over), and
joins the states it may leave by (no item, the end of an iteration,
``continue``, ``break``).  ``raise`` leaves no state; the statements after
it are analyzed with the state before it (they never run: any value is
sound there, and so they fold as the reached ones), without adding to the
state after their block.

An ``if`` narrows: in a branch the outcomes of the tests before it are
known, and a test (``is string`` / ``defined`` / ``none``, under ``not``,
``and``, ``or``) of a variable or a path (the messages, a for's message,
an item of one by a constant key) restricts its kinds there (the state
holds a path's kinds; a for's message's end with the iteration);
``'content' in m`` makes the field defined, false (of a for's message,
in range) undefined.  An
expression that always fails (an item of undefined, an operand of it) is
:data:`~.domain.FAILS`; a statement of one leaves no state, as ``raise``.

What the analysis does not know is :data:`~.domain.TOP`: the passes after
it leave such an expression to the C translation (which may refuse it).
"""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import Any

from jinja2.filters import do_float, do_indent, do_int, do_round, do_wordcount
from jinja2.utils import url_quote as _url_quote
from markupsafe import escape as _markup_escape

from . import case, class_data, ir, jsonrt
from .domain import (
    ANY,
    FAILS,
    MAX_MESSAGES,
    MAX_RANGE,
    SCALARS,
    TOP,
    UNDEFINED,
    V,
    const,
    interval,
    of,
    passing,
)
from .ir import TemplateUnsupported
from .runtime import FIELDS, JSON_FIELDS, LITERAL_MAX

_ROUNDS = 3  # rounds of a for's fixpoint before its ints widen

# The filters of Jinja's string of their operand: Python's method of it (upper,
# lower, capitalize, title (Jinja's): of the Unicode of its C, case_data).
_STR_FILTERS: dict[str, Callable[[str], str]] = {"trim": str.strip, "upper": case.upper,
                                                 "lower": case.lower,
                                                 "capitalize": case.capitalize,
                                                 "title": case.title}

# Python's str.ljust, rjust, center (width, a fillchar), zfill (width).
_PAD_METHODS = ("ljust", "rjust", "center", "zfill")
# The str methods of case of a string (of none, undefined: Jinja's error,
# not the filters' string of it): upper, lower, capitalize as those filters;
# title Python's (not Jinja's filter: see case.ptitle); swapcase, casefold
# Python's.
_CASE_METHODS: dict[str, Callable[[str], str]] = {"upper": case.upper, "lower": case.lower,
                                                  "capitalize": case.capitalize,
                                                  "title": case.ptitle,
                                                  "swapcase": case.swapcase,
                                                  "casefold": case.casefold}

# find, rfind (-1 if none), index, rindex (Python's ValueError if none) of a
# string: the index of a string in it, in code points.
_FIND_METHODS = frozenset({"find", "rfind", "index", "rindex"})

# isspace, isalpha, isdecimal, isdigit, isnumeric, isalnum (each code point
# of a non-empty string in the class, Unicode of the C's class_data), isascii;
# islower, isupper, istitle (of the case classes, class_data.CASES).
_CLASS_METHODS = frozenset(class_data.CLASSES) | {"isascii", "islower", "isupper", "istitle"}


def _str_case(name: str, s: str) -> bool:
    """Python's str.islower / isupper / istitle of *s* (CPython's), of the
    C's case classes (class_data.CASES; see P_scase)."""
    cased = prev = False
    for ch in s:
        k = next((i + 1 for i, c in enumerate(("lower", "upper", "title"))
                  if case.in_ranges(class_data.CASES[c], ord(ch))), 0)
        if name != "istitle":
            if k and k != (1 if name == "islower" else 2):
                return False
            cased = cased or k == (1 if name == "islower" else 2)
        elif k >= 2:
            if prev:
                return False
            prev = cased = True
        elif k == 1:
            if not prev:
                return False
            prev = cased = True
        else:
            prev = False
    return cased


def str_class(name: str, s: str) -> bool:
    """Python's str.<name> (one of _CLASS_METHODS) of *s*, of the C's
    Unicode (class_data)."""
    if name == "isascii":
        return s.isascii()
    if name in ("islower", "isupper", "istitle"):
        return _str_case(name, s)
    ranges = class_data.CLASSES[name]
    return s != "" and all(case.in_ranges(ranges, ord(ch)) for ch in s)

# The state: per symbol its value; per (namespace symbol, attribute) the
# attribute's.  None: not reached.
Env = dict

# The analysis' result: per reached expression its value; per reached
# SetAttr the value of its target.
Values = dict[ir.Expr | ir.SetAttr, V]


@dataclass
class _Loop:
    breaks: list[Env] = field(default_factory=list)
    continues: list[Env] = field(default_factory=list)


class Analysis:
    def __init__(self, fields: tuple[str, ...] | None, as_values: frozenset[str] = frozenset()):
        # The fields of a message the C API sets (None: any, those read
        # collected in fields_read, see message_fields).
        self.fields = fields
        # Variables set to a message (the messages) as a value (see
        # mixed_names).
        self.as_values = as_values
        self.fields_read: set[str] = set()
        # A message as a value (an item of a list or dict, ...: see
        # _escape), the keys read of a value (constant): fields it may have.
        self.msg_values = False
        self.value_keys: set[str] = set()
        # Per reached expression its value; per reached SetAttr the value of
        # its target (a namespace, or what else the name may be).
        self.values: Values = {}
        self.loops: list[_Loop] = []
        self.dead = 0  # analyzing statements that never run
        self.last: dict[ir.Expr, V] = {}  # per expression its value last evaluated
        self.any_safe = False  # a safe filter evaluated (see _of_safe)
        self.captures: list[list[V]] = []  # per macro call being analyzed: its values
        # The state after the body of the macro call analyzed last (None: it
        # fails): after a set of the call or an output of it (run in place,
        # its namespace attribute sets as Jinja's, see _first).
        self.macro_end: Env | None = None
        # the values of the calls evaluated before their expression, while it is (see _first)
        self.first: dict[int, V] = {}
        # Per macro function: its parameters' values (the join of the
        # arguments of its calls so far); those being analyzed, those whose
        # parameters changed meanwhile (analyzed again).
        self.params: dict[ir.Macro, list[V]] = {}
        self.running: set[ir.Macro] = set()
        self.changed: set[ir.Macro] = set()

    def _field(self, key: str, read: bool = False) -> bool:
        """Whether the C API sets the field *key* of a message (*read*: of
        a message the template reads it).  Not a name with a NUL (chat_set's
        end at it) nor a dict's attribute (Jinja's: the method)."""
        if "\0" in key or hasattr(dict, key):
            return False
        if self.fields is None:
            if read:
                self.fields_read.add(key)
            return True
        return key in self.fields

    def _escape(self, *values: V) -> int:
        """A message (the messages) of *values* becomes a value (a dict:
        its fields, see message_fields); 1 if one does, else 0 (of an
        unknown value: emit does not translate it)."""
        if any(v.kinds & {"msg", "msgs"} and v.kinds != TOP.kinds for v in values):
            self.msg_values = True
            return 1
        return 0

    @staticmethod
    def _whole(v: V, what: str) -> None:
        """*what* of *v* depends on all keys of a dict: of a message as a
        value (holding the fields the C API sets only) not translated."""
        if v.md:
            raise TemplateUnsupported(f"{what} of a message as a value")

    def _repr(self, v: V, what: str, items: bool = False) -> None:
        """*what* of *v* is Python's str of it (*items*: of its items): of a
        list or dict Python's repr, all keys of a message in it (see
        _whole); of a container maybe of a Markup (its repr Markup('...'))
        not translated."""
        if v.msafe > items and v.kinds - {"str", "undefined", "none", "bool", "int", "float"}:
            raise TemplateUnsupported(f"{what} of a container of a Markup")
        if v.kinds - {"str", "undefined", "none", "bool", "int"}:
            self._whole(v, what)

    def run(self, stmts: list[ir.Stmt]) -> Values:
        self.block(stmts, {})
        return self.values

    # --- expressions ---------------------------------------------------

    def expr(self, e: ir.Expr, env: Env) -> V:
        method = getattr(self, f"_expr_{type(e).__name__}", None)
        v = method(e, env) if method else TOP
        if any(self.last.get(x, TOP).fails() for x in _operands(e)):  # an operand fails
            v = FAILS
        path = _path(e, self._field)
        if path in env and not v.fails():  # a test's outcome known here (evaluated: no fail)
            v = replace(v.restrict(env[path]), err=False)
        if isinstance(e, ir.Filter) and e.name in _MARKUP:  # (whatever its operand)
            self.any_safe = True
            v = replace(v, safe=True)
        elif self.any_safe and not v.safe \
                and any(self.last.get(x, TOP).safe for x in _value_children(e)):
            v = self._of_safe(e, v)
        if self.any_safe and v.kinds - {"str", "undefined", "none", "bool", "int", "float"}:
            v = replace(v, msafe=max(v.msafe, self._msafe(e)))
        self.last[e] = v
        if self.captures:
            self.captures[-1].append(v)
        old = self.values.get(e)
        self.values[e] = v if old is None else old.join(v)
        return v

    def _msafe(self, e: ir.Expr) -> int:
        """V.msafe of *e*, a container: of its operands' (see
        _value_children), a literal's one deeper (of an item maybe a Markup
        1), an item's, a key's one less; else theirs (of an operand maybe a
        Markup 1, not of a conditional's, and / or's: a value passed on; of
        items(), dictsort, batch, slice, groupby, a pair's or a group's one
        more)."""
        if isinstance(e, ir.Filter) and (e.name in _NO_MARKUP or e.name in _MARKUP
                                         or map_filter(e) in ("length", "count")):
            return 0  # (a string, a number: no container; a list of ints)
        ws = [w for w in map(self.last.get, _value_children(e)) if w is not None]
        inner = max((w.msafe for w in ws), default=0)
        marked = any(w.safe for w in ws)
        if isinstance(e, (ir.List, ir.Dict, ir.DictOf)):
            return max(inner + 1 if inner else 0, 1 if marked else 0)
        if isinstance(e, ir.Getattr) or isinstance(e, ir.Getitem) \
                and not isinstance(e.key, ir.Slice) \
                or isinstance(e, ir.Filter) and e.name in ("first", "last", "min", "max") \
                or isinstance(e, ir.Method) and e.name in ("get", "pop"):
            return max(inner - 1, 0)
        if not isinstance(e, (ir.CondExpr, ir.And, ir.Or, ir.Let)) and marked:
            inner = max(inner, 1)
        nests = isinstance(e, ir.Filter) and e.name in ("dictsort", "items", "batch", "slice",
                                                       "groupby") \
            or isinstance(e, ir.Method) and e.name == "items"
        return inner + 1 if inner and nests else inner

    def _of_safe(self, e: ir.Expr, v: V) -> V:
        """*v*, the value of *e* of an operand it may be (see
        _value_children) a Markup (safe's, autoescape off): Jinja's Markup
        escapes the other operand of ``+`` (``*``, ``%``) and the arguments
        of most of its methods (refused; a list holding one not); ``~``
        (Python's str), some filters, of a string its characters give no
        Markup; else it may be one."""
        if isinstance(e, ir.BinOp):
            if any(self.last.get(x, TOP).safe and self.last.get(x, TOP).kinds - {"list", "slist"}
                   for x in (e.left, e.right)):
                raise TemplateUnsupported(f"{_BINOPS.get(e.op, e.op)} of a safe string")
            return replace(v, safe=True)  # (a list's +: its items)
        if isinstance(e, ir.Method) and (e.args or e.kwargs) \
                and e.name not in ("startswith", "endswith"):
            raise TemplateUnsupported(f"method {e.name} of a safe string")
        if isinstance(e, ir.Method) and e.name in ("startswith", "endswith") \
                or isinstance(e, ir.Filter) and (e.of_concat or e.name in _NO_MARKUP
                                                 or map_filter(e) in ("length", "count")) \
                or isinstance(e, ir.Filter) and e.name == "list" \
                and self.last.get(e.operand, TOP).kinds <= {"str", "undefined", "none"}:
            return v
        return replace(v, safe=True)

    def read(self, sym: ir.Sym, env: Env) -> V:
        """*sym*'s value: set in *env*, else what it starts with."""
        if sym in env:
            return env[sym]
        if sym.outer is not None:
            return self.read(sym.outer, env)
        assert sym.initial is not None  # (set by the lowering)
        return self.expr(sym.initial, env)

    def _expr_Const(self, e: ir.Const, env: Env) -> V:
        return const(e.value)

    def _expr_Undefined(self, e: ir.Undefined, env: Env) -> V:
        return UNDEFINED

    def _expr_Messages(self, e: ir.Messages, env: Env) -> V:
        return of("msgs")

    def _expr_AddGenerationPrompt(self, e: ir.AddGenerationPrompt, env: Env) -> V:
        return of("bool")

    def _expr_Tools(self, e: ir.Tools, env: Env) -> V:
        return of("none", "json")

    def _expr_Function(self, e: ir.Function, env: Env) -> V:
        return of("func")

    def _expr_Strftime(self, e: ir.Strftime, env: Env) -> V:
        return of("str", err=True)  # (no date: the render fails)

    def _expr_Name(self, e: ir.Name, env: Env) -> V:
        return self.read(e.sym, env)

    def _expr_Range(self, e: ir.Range, env: Env) -> V:
        """range(...) of a for's iterable (see _range): its items; elsewhere
        (only its items taken, see lower._seq) the list of its ints; as a
        value (see ir.Range) its kind range (its tests; elsewhere not
        translated, see emit)."""
        r = self._range(e, env)
        if e.of_for or r.fails() or e.value:
            return r
        return of("list", err=r.err)

    def _range(self, e: ir.Range, env: Env) -> V:
        """range(...): Python's of ints (bools 1 / 0, a value of the tools
        its int); its items' bounds (see the kind range), it fails of other
        arguments, a step 0, more than MAX_RANGE items."""
        args = [self.expr(x, env) for x in e.args]
        ints = {"int", "bool"}
        if any(a.fails() or not a.kinds & (ints | {"json"}) for a in args):
            return FAILS  # (no int: Python's error)
        if any(not a.kinds <= ints | {"json", "undefined", "none", "str"} for a in args):
            raise TemplateUnsupported("range of other than ints")
        step = 1
        if len(args) == 3:
            if not args[2].exact() or not args[2].kinds <= ints:
                raise TemplateUnsupported("range with a step not a constant")
            step = int(args[2].value)  # ty: ignore[invalid-argument-type]
            if step == 0:
                return FAILS
        err = any(a.err or not a.kinds <= ints for a in args)

        def bounds(a: V) -> tuple[float, float]:
            return (0, 1) if a.kinds == {"bool"} else (a.lo, a.hi) if a.kinds == {"int"} \
                else (-math.inf, math.inf)
        start, stop = ((0, 0), bounds(args[0])) if len(args) == 1 else map(bounds, args[:2])
        if step > 0:
            lo, hi, most = start[0], stop[1] - 1, (stop[1] - start[0]) / step
        else:
            lo, hi, most = stop[0] + 1, start[1], (start[1] - stop[0]) / -step
        err = err or most > MAX_RANGE
        return V(frozenset({"range"}), ANY, err, None, lo, hi)

    def _expr_Item(self, e: ir.Item, env: Env) -> V:
        kinds = self.values.get(e.loop.iter, TOP).kinds
        if kinds == {"range"}:  # an int in its bounds
            it = self.values[e.loop.iter]
            return interval(it.lo, it.hi)
        if kinds & _DYNAMIC:  # of the tools, a list, a dict
            # (an element, a key; of a list maybe undefined: [x])
            v = of("json", *(("undefined",) if kinds & {"slist", "list"} else ()))
            it = self.values.get(e.loop.iter, TOP)
            # (a list's Markup: an item)
            return replace(v, md=it.md, safe=it.safe, msafe=max(it.msafe - 1, 0))
        if _chars(kinds) or kinds == {"strs"}:
            return of("str")  # a character of the string, a split's piece
        return of("msg")  # a message of the for over the messages: in range

    def _expr_LoopVar(self, e: ir.LoopVar, env: Env) -> V:
        # (of a string's characters, maybe a string of the tools: as many as
        # its code points; a for over the tools' array is not told apart (its
        # value's kind is known at the render only): its ints checked as of a
        # string, at most 2147483647 iterations instead of 65536)
        kinds = self.values.get(e.loop.iter, TOP).kinds
        return of("loop", value="chars" if _chars(kinds) or kinds & (_DYNAMIC | {"range", "strs"})
                  else ANY)  # (a range: up to MAX_RANGE items; a split's: its string's + 1)

    def _expr_Getattr(self, e: ir.Getattr, env: Env) -> V:
        obj = self.expr(e.obj, env)
        if obj.kinds == {"undefined"}:  # Jinja's undefined has no attribute: fails
            return FAILS
        return self._item(obj, e.attr, isinstance(e.obj, ir.Item), env, attr=True)

    def _expr_Getitem(self, e: ir.Getitem, env: Env) -> V:
        obj = self.expr(e.obj, env)
        if obj.gen and e.of_filter not in ("", "last"):
            # | items as a value iterated by first, reverse (of a mapping
            # its pairs; last: Python's reversed of it fails, the render
            # by P_jgen's -2)
            name = "first" if e.of_filter == "first" else "reverse"
            raise TemplateUnsupported(f"a generator (| items as a value) iterated (filter {name})")
        key = self.expr(e.key, env) if not isinstance(e.key, ir.Slice) else None
        reverse_str = e.of_filter in ("reverse_str", "reverse_jstr") or e.of_filter == "reverse" \
            and "str" in obj.kinds and reversible_str(obj.kinds)  # (iterated: its code points)
        if reverse_str:  # (x | reverse elsewhere, see ir.Getitem)
            if not reversible_str(obj.kinds, e.of_filter == "reverse_jstr"):
                return TOP  # refused (see emit)
            if not obj.kinds & {"str", "json"}:  # (Python's reversed, list of None: its error)
                return FAILS
            # (of undefined Jinja's reversed iterator, as a string its
            # address: the render fails, see P_jslice; of a value of the
            # tools not a string so, see P_jrev)
            err = obj.err or bool(obj.kinds & {"none", "undefined", "json"})
            if obj.exact() and isinstance(obj.value, str):
                return of("str", value=obj.value[::-1], err=err)
            return of("str", err=err)
        if e.of_filter == "reverse":  # (a for's iterable, see ir.Getitem)
            if obj.kinds == {"undefined"}:  # (Jinja's reversed of it: no items)
                return UNDEFINED.failing(obj.err)
            if obj.kinds == {"none"}:  # (Python's list(None): its error)
                return FAILS
            if not reversible(obj.kinds):  # refused (see emit)
                return TOP
            if obj.kinds not in ({"msgs"}, {"strs"}) and not obj.kinds <= {"list", "slist"}:
                # Of a value of the tools, a string: Python's list of it
                # reversed (of undefined empty; of none, a number, a bool
                # Python's error: see emit, P_jlist)
                return of("list", err=obj.err or not obj.kinds <= {"undefined"})
        if obj.kinds == {"strs"} and isinstance(e.key, ir.Slice):
            # A split's pieces sliced (also reversed where iterated): Python's
            # subscript of their list (a bound not an int nor none, a step 0:
            # its error; see P_jslice); of none, undefined Jinja's error.
            for x in (e.key.start, e.key.stop, e.key.step):
                if x is not None:
                    self.expr(x, env)
            return of("list", err=True)
        filt = "" if e.of_filter == "reverse" else e.of_filter  # (else as x[::-1])
        if filt == "last" and generator(e.obj):
            return FAILS  # (Python's reversed of a generator: its error)
        if filt and obj.kinds == {"sel"} and obj.value == ():
            return UNDEFINED.failing(obj.err)  # (an empty selection: of no tools)
        if filt and obj.kinds == {"sel"}:
            # Of a selection its message 0 / -1 (of an empty one undefined;
            # | last of a generator: above).
            return of("msg", "undefined", err=obj.err)
        if filt and not first_last(obj.kinds):
            # | first, | last: as item 0, -1 only of a sequence (of a dict
            # its key; of a generator, a selection, its item): refused where
            # translated (see emit)
            return TOP
        if filt and obj.kinds and obj.kinds <= {"str", "none", "undefined"}:
            # Of a string its code point 0, -1 (of an empty one, of undefined
            # undefined; of none Python's error: see P_fchar).
            err = obj.err or "none" in obj.kinds
            if obj.exact() and isinstance(obj.value, str) and obj.value:
                return of("str", value=obj.value[0 if filt == "first" else -1], err=err)
            return of(*({"str", "undefined"} if "str" in obj.kinds else {"undefined"}), err=err)
        if filt and _jsonish(obj):
            # Of a value of the tools, a list, a dict: its item 0 / -1, its
            # first / last key, its code point (of an empty one, of
            # undefined undefined; of none, a number, a bool Python's error:
            # see P_jfl); of a message as a value (a dict) its key: the
            # order of its fields not kept
            if obj.md:
                raise TemplateUnsupported(f"filter {filt} of a message as a value")
            err = obj.err or bool(obj.kinds & {"json", "none"})
            return of("json", "undefined", err=err)
        if obj.kinds == {"undefined"}:  # nor an item
            return FAILS
        if _jsonish(obj) and isinstance(e.key, ir.Slice):
            # A slice of a value of the tools (a list, a string; of another
            # value Python's error, see P_jslice).
            for x in (e.key.start, e.key.stop, e.key.step):
                if x is not None:
                    self.expr(x, env)
            if obj.kinds <= {"list", "slist"}:  # (of a list built at render time,
                # a list literal: a list, see P_jslice)
                return replace(of("list", err=True), md=obj.md)
            return replace(of("json", err=True), md=obj.md)
        if _jsonish(obj) and key is not None and key.kinds <= {"int", "str"} and key.kinds:
            # An item of a value of the tools: maybe undefined; of undefined
            # fails.
            md = obj.md
            if obj.md and "str" in key.kinds:
                if not isinstance(key.value, str) or key.kinds != {"str"}:
                    raise TemplateUnsupported("an item by a key known only at the render"
                                              " of a message as a value")
                self.value_keys.add(key.value)
                md = _md_key(obj.md)  # (a field of it, an item of a dict)
            v = of("json", "undefined", err=obj.err or key.err or "undefined" in obj.kinds)
            return replace(v, md=md)
        if obj.kinds == {"msgs"}:
            if isinstance(e.key, ir.Slice):
                err = False  # a bound other than an int or none fails
                for x in (e.key.start, e.key.stop, e.key.step):
                    if x is not None:
                        v = self.expr(x, env)
                        err = err or v.err or not v.kinds <= {"int", "none"}
                return of("msgs", err=err)
            if key is not None and key.kinds and key.kinds <= {"int", "bool"}:
                # (a bool as 0 / 1) out of range: undefined
                return of("msg", "undefined", err=key.err)
            if key is not None and key.kinds & _DYNAMIC \
                    and key.kinds <= _DYNAMIC | {"int", "bool", "none", "undefined"}:
                # By a value, maybe an int (P_jmidx): an int's message, else
                # (out of range, another kind, a name the list lacks)
                # undefined; a list method's name, one starting with _ fails.
                return of("msg", "undefined", err=key.err or "json" in key.kinds)
        if obj.kinds == {"sel"} and key is not None and key.kinds == {"int"}:
            # Item k of a selection: out of range (of one not a list: always)
            # undefined.
            return of("msg", "undefined", err=obj.err or key.err)
        if obj.kinds == {"strs"} and key is not None and key.kinds == {"int"}:
            # A split's piece k (from the end if negative): out of range
            # undefined; there is always one piece (0, -1 in range) but of
            # a split of whitespace (see V.empty).
            err = obj.err or key.err
            if key.exact():
                if isinstance(obj.value, tuple) and isinstance(key.value, int):
                    if -len(obj.value) <= key.value < len(obj.value):
                        return of("str", value=obj.value[key.value], err=err)
                    return of("undefined", err=err)
                if key.value in (0, -1) and not obj.empty:
                    return of("str", err=err)
            return of("str", "undefined", err=err)
        if ("str" in obj.kinds and obj.kinds <= {"str", "undefined"}
                and isinstance(e.key, ir.Slice)):
            # Jinja's slice of a string (Python's subscript, not its getitem:
            # code points, a bound, the step int or none); of undefined, a
            # step 0 fails.  (Of none: Python's error, but Jinja's optimizer
            # folds a constant expression by its getitem, undefined: not
            # decided here.)
            bounds = [None if x is None or absent(x) else self.expr(x, env)
                      for x in (e.key.start, e.key.stop, e.key.step)]
            if all(b is None or b.kinds == {"int"} for b in bounds):
                step = bounds[2]
                err = (obj.err or "undefined" in obj.kinds
                       or any(b is not None and b.err for b in bounds)
                       or (step is not None and not (step.exact() and step.value != 0)))
                if obj.exact() and isinstance(obj.value, str) \
                        and all(b is None or b.exact() for b in bounds):  # (bounds: ints)
                    lo, hi, st = (b.value if b is not None and isinstance(b.value, int)
                                  else None for b in bounds)
                    if st == 0:
                        return FAILS
                    return of("str", value=obj.value[lo:hi:st], err=err)
                return of("str", err=err)
        if stringish(obj) and key is not None and key.kinds == {"int"}:
            # Jinja's getitem of a string: its code point k (from the end if
            # negative); out of range, of none: undefined; of undefined fails.
            err = obj.err or key.err or "undefined" in obj.kinds
            if obj.exact() and key.exact():
                if isinstance(obj.value, str) and isinstance(key.value, int) \
                        and -len(obj.value) <= key.value < len(obj.value):
                    return of("str", value=obj.value[key.value], err=err)
                return of("undefined", err=err)
            return of(*({"str", "undefined"} if "str" in obj.kinds else {"undefined"}), err=err)
        if key is not None and key.kinds == {"str"} and isinstance(key.value, str):
            return self._item(obj, key.value, isinstance(e.obj, ir.Item), env, attr=False)
        return TOP

    def _item(self, obj: V, key: str, item: bool, env: Env, attr: bool) -> V:
        """``obj.key`` / ``obj[key]``; *item*: obj is a for's message."""
        if _jsonish(obj):  # of a value of the tools (see _expr_Getitem)
            if obj.md and not (attr and hasattr(dict, key)):  # (Jinja: the method)
                self.value_keys.add(key)
            v = of("json", "undefined", err=obj.err or "undefined" in obj.kinds)
            return replace(v, md=_md_key(obj.md))
        if obj.kinds == {"msg"} or obj.kinds == {"msg", "undefined"}:
            # A message out of range (undefined): its fields fail.
            err = not item or obj.err
            if hasattr(dict, key):  # Jinja: the dict's method (see emit)
                return TOP
            if self._field(key, read=True):  # NULL: left out
                if key in JSON_FIELDS:  # a JSON value (chat_set_json's)
                    return of("json", "undefined", err=err)
                return of("str", "undefined", err=err)
            return of("undefined", err=err)  # the C API sets no other field
        if stringish(obj) and no_attribute(key):
            # Jinja: of a string (none) an attribute it lacks is undefined
            # (an item of a str key: the attribute); of undefined it fails.
            return of("undefined", err=obj.err or "undefined" in obj.kinds)
        if obj.kinds == {"ns"} and obj.value is not ANY and attr:
            return env.get((obj.value, key), UNDEFINED).failing(obj.err)
        if obj.kinds == {"loop"} and attr:
            # (of a string's characters at most 2^31 - 1: see emit)
            n = 2**31 - 1 if obj.value == "chars" else MAX_MESSAGES
            bounds = {"index0": (0, n - 1), "index": (1, n), "length": (1, n),
                      "revindex0": (0, n - 1), "revindex": (1, n)}
            if key in bounds:
                return interval(*bounds[key])
            if key in ("first", "last"):
                return of("bool")
            if key in ("previtem", "nextitem") and obj.value is ANY:  # of the messages
                return of("msg", "undefined")  # (at the first, the last: undefined)
        return TOP

    def _expr_BinOp(self, e: ir.BinOp, env: Env) -> V:
        a, b = (_defined(self.expr(x, env)) for x in (e.left, e.right))
        if e.op in _TYPED_OPS and (a.fails() or b.fails() or _type_error(e.op, a, b)):
            return FAILS  # (an operand fails, else Python's TypeError)
        if e.op in ("add", "sub", "mul", "mod", "floordiv", "pow"):
            a, b = _numeric(a), _numeric(b)
        err = a.err or b.err
        if _floating(e.op, a, b):
            return _arith(e.op, a.value, b.value, err)
        if e.op in ("add", "sub") and a.kinds == b.kinds == {"int"}:
            # Python's ints (unbounded); the C translation checks at run time
            # what may not fit 32 bits (beyond: the error flag, see emit).
            if e.op == "add":
                return interval(a.lo + b.lo, a.hi + b.hi, err)
            return interval(a.lo - b.hi, a.hi - b.lo, err)
        if e.op in ("add", "sub") and {"int"} in (a.kinds, b.kinds) \
                and "json" in a.kinds | b.kinds \
                and a.kinds | b.kinds <= {"json", "int", "bool", "none"}:
            # An int and a value of the tools (maybe none, a bool, an int;
            # undefined: failing, see _defined): Python's int (of a number,
            # a bool), else it fails.
            return interval(-math.inf, math.inf, True)
        if e.op == "mod" and a.kinds == b.kinds == {"int"}:
            return _mod(a, b, err)
        if e.op == "floordiv" and a.kinds == b.kinds == {"int"}:
            return _floordiv(a, b, err)
        if e.op == "pow" and a.kinds == b.kinds == {"int"}:
            return _pow(a, b, err)
        if e.op == "mul" and {"str"} in (a.kinds, b.kinds) and {"int"} in (a.kinds, b.kinds):
            # Python's repetition of a string (n <= 0: ""); known ones
            # folded (of at most _REPEAT_FOLD characters).
            s, n = (a.value, b.value) if a.kinds == {"str"} else (b.value, a.value)
            known = isinstance(s, str) and isinstance(n, int) and not err \
                and len(s) * max(n, 0) <= _REPEAT_FOLD
            return of("str", value=s * n if known else ANY, err=err)
        if e.op == "mul" and any(
                x.kinds and x.kinds <= {"slist", "list", "msgs"}
                and y.kinds and y.kinds <= {"int", "json"} for x, y in ((a, b), (b, a))):
            # Python's repetition of a list (the messages: a list of their
            # dicts; n <= 0: none) by an int (a value of the tools: an int,
            # a bool, else Python's error).
            listed, count = (a, b) if a.kinds <= {"slist", "list", "msgs"} else (b, a)
            md = max(listed.md, self._escape(listed))
            return replace(of("list", err=err or "json" in count.kinds), md=md)
        if e.op == "mul" and a.kinds == b.kinds == {"int"}:
            # Python's ints (unbounded); checked at run time as + (see emit).
            ends = [_times(x, y) for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
            return interval(min(ends), max(ends), err)
        if e.op in ("mul", "mod", "floordiv", "pow") \
                and a.kinds | b.kinds <= {"json", "int"} \
                and "json" in a.kinds | b.kinds:
            # Of values of the tools and ints: Python's int of an int, a
            # bool (a repetition of a string, a list, a string's % format,
            # a float not translated: fails; but compared with an int, a
            # string's format a string, never equal: see emit's _mod_eq).
            return interval(-math.inf, math.inf, True)
        if e.op == "add" and values_add([a.kinds, b.kinds]):
            # Of values of the tools (or such a sum; maybe ints, bools,
            # none: of a conditional, a get): Python's + by their kinds at
            # the render (lists, strings, numbers), else it fails (a
            # message in a list: as of lists below).
            md = max(self._escape(a, b), a.md, b.md)
            return replace(of("json", "list", err=True), md=md)
        if e.op == "add" and a.kinds == b.kinds == {"slist"}:  # (Python's list +)
            return of("slist", err=err)
        if e.op == "add" and a.kinds and b.kinds and (a.kinds | b.kinds) <= _DYNAMIC | {"msgs"} \
                and (a.kinds | b.kinds) & {"slist", "list"}:
            # Of lists (of a value of the tools: an array, else fails; the
            # messages: a list of dicts).
            md = max(self._escape(a, b), a.md, b.md)
            return replace(of("list", err=err or "json" in a.kinds | b.kinds), md=md)
        if e.op == "add" and a.kinds <= {"str", "undefined", "none"} \
                and b.kinds <= {"str", "undefined", "none"}:
            # Of strings; any other operand fails.
            err = err or a.kinds != {"str"} or b.kinds != {"str"}
            both = isinstance(a.value, str) and isinstance(b.value, str)  # (known, not err)
            return of("str", value=a.value + b.value if both and not err else ANY, err=err)
        return TOP

    def _expr_Neg(self, e: ir.Neg, env: Env) -> V:
        a = _numeric(_defined(self.expr(e.operand, env)))
        if a.kinds == {"float"} and a.exact():
            return replace(const(-_number(a.value)), err=a.err)
        if a.kinds == {"int"}:
            return interval(-a.hi, -a.lo, a.err)
        if "json" in a.kinds and a.kinds <= {"json", "int", "bool", "none"}:
            # A value of the tools (maybe an int, a bool): Python's -x of an
            # int (see P_jint: within 32 bits), else it fails (a float too).
            return interval(-2147483647, 2147483647, True)
        if a.fails() or a.kinds <= _NOT_NUMBERS:  # (Python's TypeError)
            return FAILS
        return TOP

    def _expr_Compare(self, e: ir.Compare, env: Env) -> V:
        values = [self.expr(e.left, env)] + [self.expr(x, env) for _, x in e.ops]
        if e.ops[0][0] in _ORDERS:  # (its first pair: undefined's error, Python's TypeError)
            a, b = (_defined(v) for v in values[:2])
            if a.fails() or b.fails() or _type_error(e.ops[0][0], a, b):
                return FAILS
        err = any(v.err for v in values) or any(
            not _comparable(op, a, b) for (op, _), a, b in zip(e.ops, values, values[1:]))
        if len(e.ops) == 1 and e.ops[0][0] in ("in", "notin"):
            t = self._contains(values[0], e.ops[0][1], values[1], env)
            if t is not None:
                return of("bool", value=t == (e.ops[0][0] == "in"), err=err)
        if len(e.ops) == 1 and all(v.exact() for v in values):
            op = e.ops[0][0]
            a, b = (_py(v) for v in values)
            if op in ("eq", "ne"):
                return of("bool", value=(a == b) == (op == "eq"), err=err)
            if op in _ORDERS and _comparable(op, *values):  # (of numbers, of strings)
                return of("bool", value=_ORDERS[op](a, b), err=err)
        if all(v.kinds == {"int"} for v in values):  # of ints: by their intervals
            outcomes = {_interval_compare(op, a, b)
                        for (op, _), a, b in zip(e.ops, values, values[1:])}
            if False in outcomes:  # (Python's chain: and of its pairs)
                return of("bool", value=False, err=err)
            if outcomes == {True}:
                return of("bool", value=True, err=err)
        return of("bool", err=err)

    def _contains(self, a: V, right: ir.Expr, b: V, env: Env) -> bool | None:
        """``a in b`` (*right*: b's expression) where known: of a message
        (a dict: its keys, the fields the C API sets), of undefined (no
        items), of strings (a substring)."""
        if b.kinds == {"undefined"}:
            return False
        if _jsonish(b) and b.md:  # (a key of it: see message_fields)
            if not isinstance(a.value, str) or a.kinds != {"str"}:
                raise TemplateUnsupported("in by a key known only at the render"
                                          " of a message as a value")
            self.value_keys.add(a.value)
        if b.kinds <= {"msg", "undefined"}:
            if a.kinds <= {"int", "bool", "none", "undefined"}:  # no key of it
                return False
            if a.kinds != {"str"} or not isinstance(a.value, str):
                return None
            if not self._field(a.value, read=True):  # the C API sets no other field
                return False
            path = _path(right, self._field)
            if b.kinds != {"msg"} or path is None:  # (out of range: false)
                return None
            field = env.get(path + (a.value,))
            if field is not None and "undefined" not in field:
                return True
            return False if field == {"undefined"} else None
        if a.kinds == b.kinds == {"str"} and isinstance(a.value, str) \
                and isinstance(b.value, str):
            return a.value in b.value
        return None

    def _expr_Not(self, e: ir.Not, env: Env) -> V:
        a = self.expr(e.operand, env)
        t = a.truth()
        return of("bool", value=ANY if t is None else not t, err=a.err)

    # Jinja's `and` / `or` give an operand; the right one is not evaluated
    # when the left decides (evaluated: where the left's truth value is the
    # other, see _narrow).
    def _expr_And(self, e: ir.And, env: Env) -> V:
        a = self.expr(e.left, env)
        t = a.truth()
        if t is False and not a.err:  # (else not folded: the right is translated)
            return a
        b = self.expr(e.right, self._narrow(env, e.left, True))
        if t is True:
            return b.failing(a.err)
        # a (falsy) or b: falsy if b is.
        return a.join(b).with_truth(False if b.truth() is False else None)

    def _expr_Or(self, e: ir.Or, env: Env) -> V:
        a = self.expr(e.left, env)
        t = a.truth()
        if t is True and not a.err:  # (else not folded: the right is translated)
            return a
        b = self.expr(e.right, self._narrow(env, e.left, False))
        if t is False:
            return b.failing(a.err)
        # a (truthy) or b: truthy if b is.
        return a.join(b).with_truth(True if b.truth() is True else None)

    def _expr_CondExpr(self, e: ir.CondExpr, env: Env) -> V:
        test = self.expr(e.test, env)
        if test.fails():  # (Jinja's error in the test: neither branch evaluated)
            return FAILS
        t = test.truth()
        if t is not None and not test.err:  # one branch evaluated
            return self.expr(e.then if t else e.else_, self._narrow(env, e.test, t))
        a = self.expr(e.then, self._narrow(env, e.test, True))
        b = self.expr(e.else_, self._narrow(env, e.test, False))
        if a.kinds & {"msg"} and b.kinds & _DYNAMIC or b.kinds & {"msg"} and a.kinds & _DYNAMIC:
            # Of a message and a value: a value (see emit)
            md = max(self._escape(a, b), a.md, b.md)
            v = of("json", *((a.kinds | b.kinds) & {"none", "undefined"}),
                   err=a.err or b.err or test.err)
            return replace(v, md=md)
        return a.join(b).failing(test.err)

    def _expr_Let(self, e: ir.Let, env: Env) -> V:
        value = self.expr(e.value, env)
        if value.fails():
            return FAILS
        # (the value's error: the Let's, also where the body does not read it)
        return self.expr(e.body, {**env, e.sym: value}).failing(value.err)

    def _expr_Test(self, e: ir.Test, env: Env) -> V:
        a = self.expr(e.operand, env)
        for x in [*e.args, *e.kwargs.values()]:
            self.expr(x, env)
        if e.args or e.kwargs:  # (divisibleby 0, in of a non-container: fail)
            return of("bool", err=True)
        if generator(e.operand) and e.name in GENERATOR_TESTS:
            # Not iterated: its items' error none, its operand's, its arguments'
            # the render's.
            g = e.operand
            assert isinstance(g, ir.Filter)
            err = any(self.last[x].err for x in (g.operand, *g.args, *g.kwargs.values()))
            return of("bool", value=GENERATOR_TESTS[e.name], err=err)
        t = a.test(e.name)
        return of("bool", value=ANY if t is None else t, err=a.err)

    def _min_max(self, e: ir.Filter, a: V, args: list[V], kwargs: dict[str, V]) -> V | None:
        """Jinja's min / max (do_min: Python's min of the items by the key,
        see minmax_options): of a list literal of ints an int within theirs;
        of an empty one undefined; of known items folded; of a value of the
        tools, a list built at render time (a generator too), a string, a
        list literal of such values, strings, numbers, bools, none a value
        (see P_jminmax); of a call min does not take
        Python's error; else None (not translated)."""
        names = ("case_sensitive", "attribute")
        if len(args) > len(names) or not set(kwargs) <= set(names) \
                or any(n in kwargs for n in names[:len(args)]):
            return FAILS  # (Python's TypeError of the call)
        options = minmax_options(e)
        if options is None:
            return None
        cs, parts = options
        if not isinstance(e.operand, ir.List):
            if a.kinds and (_jsonish(a) or _chars(a.kinds)):
                # (of a value, a list built at render time, a generator: of
                # its items, see P_jminmax; of a message as a value its keys)
                self._whole(a, f"filter {e.name}")
                return of("json", "undefined", err=True)
            if a.kinds == {"undefined"} or a.kinds == {"sel"} and a.value == ():
                return UNDEFINED.failing(a.err)  # (Jinja's: iterated as empty)
            if a.kinds and a.kinds <= {"int", "bool", "float", "none"}:
                return FAILS  # (Python's TypeError: not iterable)
            return None
        items = [self.last[x] for x in e.operand.items]  # (of a above)
        err = any(v.err for v in items)
        if not items:
            return UNDEFINED
        if not parts and all(v.kinds == {"int"} for v in items):
            pick = min if e.name == "min" else max  # (known items: lo == hi, the value)
            return interval(pick(v.lo for v in items), pick(v.hi for v in items), err)
        if not parts and any(v.kinds == {"undefined"} for v in items):
            return UNDEFINED if len(items) == 1 else FAILS  # (Jinja's: compared, its error)
        if not parts and all(v.exact() and not v.err for v in items):  # (folded: Jinja's)
            pick = min if e.name == "min" else max
            try:
                value = pick((v.value for v in items),
                             key=lambda x: x.lower() if isinstance(x, str) and not cs else x)
            except TypeError:  # (Python's error: not ordered)
                return FAILS
            return const(value)
        if all(v.kinds <= {"json", "int", "bool", "float", "none", "str", "undefined"}
               for v in items) and (parts or any(v.kinds & {"json", "str"} for v in items)):
            return of("json", "undefined", err=True)  # (see P_jminmax)
        return TOP.failing(err)

    def _expr_Filter(self, e: ir.Filter, env: Env) -> V:
        a = self.expr(e.operand, env)
        args = [self.expr(x, env) for x in e.args]
        kwargs = {k: self.expr(x, env) for k, x in e.kwargs.items()}
        names = ("case_sensitive", "attribute")  # (Jinja's unique: its parameters)
        if e.name == "unique" and (len(args) > len(names) or not set(kwargs) <= set(names)
                                   or any(n in kwargs for n in names[:len(args)])):
            return FAILS  # (Python's TypeError of the call: before its items)
        if e.name == "length" and not e.args and not e.kwargs \
                and generator(e.operand):
            return FAILS  # (Python's len of a generator: its error)
        if e.name == "int":
            return _int(a, args, kwargs)
        if e.name == "abs" and not e.args and not e.kwargs and a.exact() \
                and isinstance(a.value, (int, float)):  # (folded: Python's abs; a bool too)
            return replace(const(abs(a.value)), err=a.err)
        if e.name == "abs" and not e.args and not e.kwargs and not a.exact():
            # Python's abs: of an int an int (within ours: see emit), of a
            # bool 0 or 1, of a value of the tools (maybe an int, a bool
            # built at render time) a value (of another Python's error).
            if a.kinds == {"int"}:
                return interval(0 if a.lo <= 0 <= a.hi else min(abs(a.lo), abs(a.hi)),
                                max(abs(a.lo), abs(a.hi)), a.err)
            if a.kinds == {"bool"}:
                return interval(0, 1, a.err)
            if "json" in a.kinds and a.kinds <= {"json", "int", "bool", "undefined", "none",
                                                 "str"}:
                return of("json", err=True)
        if e.name == "float":
            return _float(a, args, kwargs)
        if e.name == "indent" and "str" in a.kinds and a.kinds <= {"str", "none", "undefined"}:
            opts = indent_args(args, kwargs)  # (else: not translated)
            if opts is not None and a.exact() and isinstance(a.value, str):
                return replace(const(do_indent(a.value, *opts)), err=a.err)
            if opts is not None:
                return of("str", err=a.err or a.kinds != {"str"})  # (see P_indent)
        if e.name == "round":
            return _round(a, args, kwargs)
        if e.name == "sum":
            items = [self.last[x] for x in e.operand.items] \
                if isinstance(e.operand, ir.List) else None  # (of a above)
            return _sum(e, a, items, args, kwargs)
        if e.name in ("min", "max"):
            v = self._min_max(e, a, args, kwargs)
            if v is not None:
                return v
        if e.name == "length" and a.kinds and a.kinds <= {"none", "int", "float", "bool"}:
            return FAILS  # (Python's len of it: TypeError)
        if e.name == "length" and a.kinds and a.kinds <= {"msgs", "sel"}:
            return interval(0, MAX_MESSAGES, a.err)
        if e.name == "length" and _chars(a.kinds) and not e.args and not e.kwargs:
            # Python's len of a string: its code points (of undefined 0, of
            # none it fails; beyond 2^31 - 1 the C's error, see emit).
            if a.exact():
                value = 0 if a.kinds == {"undefined"} else len(str(a.value))
                return replace(const(value), err=a.err)
            return interval(0, 2**31 - 1, err=True)
        if e.name == "length" and a.kinds == {"strs"} and not e.args and not e.kwargs:
            # The count of a split's pieces (at least one, of whitespace
            # maybe none; beyond 2^31 - 1 the C's error, see emit: maybe
            # failing, as a string's length).
            if a.exact() and isinstance(a.value, tuple):
                return replace(const(len(a.value)), err=a.err)
            return interval(0 if a.empty else 1, 2**31 - 1, err=True)
        if e.name == "length" and a.kinds == {"slist"} and not e.args and not e.kwargs:
            return interval(0, 2**31 - 1, err=True)  # (beyond: the C's error, see emit)
        if e.name == "join" and (_jsonish(a) or _chars(a.kinds)) and len(e.args) <= 1 \
                and not e.kwargs and all(x.kinds for x in args):
            # Jinja's join (no attribute): str of the separator ("" of
            # undefined; of another value Python's str, as | string) between
            # the items (of a list of strings; of a string its characters,
            # of a dict its keys; of none fails).
            self._repr(a, "filter join", items=True)
            for x in args:
                self._repr(x, "separator of join")
            return of("str", err=a.err or a.kinds != {"slist"} or any(
                x.err or x.kinds - {"str", "undefined", "none", "bool", "int"} for x in args))
        bound = replace_args(e) if e.name == "replace" else None
        if bound is not None and a.kinds and all(self.last[x].kinds for x in bound[:2]) \
                and (bound[2] is None or self.last[bound[2]].kinds <= {"int", "bool", "none"}):
            # Jinja's replace: Python's str.replace of Python's str of the
            # operand, old and new (as | string: of a value of the tools its
            # str, a container's repr; of a method fails), count an int (a
            # bool as one; none: all).
            vals = [a, self.last[bound[0]], self.last[bound[1]]]
            for x in vals:
                self._repr(x, "filter replace")
            c = None if bound[2] is None else self.last[bound[2]]
            plain = {"str", "undefined", "none", "bool", "int"}
            if all(x.exact() and x.kinds <= plain for x in vals) \
                    and (c is None or c.exact() and c.kinds <= {"int", "bool", "none"}):
                strs = ["" if x.kinds == {"undefined"} else str(x.value) for x in vals]
                n = c.value if c is not None and isinstance(c.value, int) else -1  # (a bool too)
                return of("str", value=strs[0].replace(strs[1], strs[2], n),
                          err=any(x.err for x in vals) or c is not None and c.err)
            # (fails of an operand that fails, of a container (see _repr:
            # a message's keys, a method), of a count of mixed kinds beyond
            # C's int range (see emit: P_rcount))
            return of("str", err=any(x.err or x.kinds - plain for x in vals)
                      or c is not None and (c.err or len(c.kinds) > 1 and "int" in c.kinds
                                            and (c.lo < -2**31 + 1 or c.hi > 2**31 - 1)))
        if e.name == "length" and _jsonish(a) and not e.args and not e.kwargs:
            if "json" in a.kinds:  # (maybe a dict)
                self._whole(a, "filter length")
            return interval(0, 2**31 - 1, err=True)  # (of a number, none: fails)
        if e.name == "tojson" and _jsonish(a) and json_options(e) is not None:
            self._whole(a, "filter tojson")
            return of("str", err=True)  # (of undefined: fails)
        if e.name in ("selectattr", "rejectattr") and a.kinds == {"msgs"} and attr_test(e):
            # A selection of the messages (sel): a message (a dict) lacking
            # the attribute gives undefined, a test of it never fails.
            name = e.args[0]
            assert isinstance(name, ir.Const) and type(name.value) is str  # (see attr_test)
            self._field(name.value, read=True)  # (a field the C API sets for it)
            return of("sel", err=a.err)
        if e.name in ("selectattr", "rejectattr") and a.kinds \
                and a.kinds <= {"str", "none", "undefined"} and attr_test(e) \
                and _of_chars(e) is False:
            # Of a string its characters (none, undefined: no items), each
            # lacking the attribute: none taken (the test of undefined).
            return of("sel", value=(), err=a.err)
        if select_attribute(e) is not None and a.kinds \
                and (a.kinds <= {"msgs", "sel"} or _jsonish(a.restrict(a.kinds - {"msgs"}))):
            # Jinja's selectattr (rejectattr) of a value: the items of
            # Python's iteration of it (as list; of it false none) whose
            # attribute (Jinja's getitem of each part; of undefined Jinja's
            # error) passes the test; a generator, translated as a list
            # only (see emit).  Of a message as a value (the messages too,
            # see mixed_names) its field read; of one (maybe a dict: its
            # keys iterated, the caller's) not translated (see _whole); of
            # a selection of the messages (not one known empty) its dicts
            # (as of map).
            if "json" in a.kinds:
                self._whole(a, f"filter {e.name}")
            md = max(a.md, self._escape(a), self._escape(of("msgs")) if _selection(a) else 0)
            key = md
            for part in select_attribute(e) or ():  # (by each part, see _md_key)
                if key and isinstance(part, str) and not hasattr(dict, part):
                    self.value_keys.add(part)
                key = _md_key(key) if isinstance(part, str) else key
            if (bound := runtime_test(e)) is not None:
                # (its argument a value: compared as a whole, see P_jselattr)
                w = self.last[bound[1]]
                if (w.kinds & {"msg", "msgs", "sel"} or w.md) and w.kinds != TOP.kinds:
                    # (a message's dict: the caller's keys; also in a list)
                    raise TemplateUnsupported(f"filter {e.name} with an argument of a message")
                self._whole(w, f"filter {e.name} with an argument")
                if w.gen:
                    raise TemplateUnsupported(f"filter {e.name} with an argument of a "
                                              "generator")
                if key and not w.kinds <= SCALARS:
                    # (a message's dict and another dict, maybe in it: see P_jeq)
                    raise TemplateUnsupported(f"filter {e.name} of a message with an argument "
                                              "maybe a container")
            return replace(of("list", err=True), md=md)
        if e.name == "list" and not e.args and not e.kwargs and a.kinds <= {"sel", "msgs"} \
                and a.kinds:
            # (of the messages, a selection: the same items)
            return of("sel", value=() if a.kinds == {"sel"} and a.value == () else ANY,
                      err=a.err)
        if e.name == "list" and not e.args and not e.kwargs and a.kinds \
                and (_jsonish(a) or _chars(a.kinds)):
            # Python's list of it: a list's, an array's items, a dict's keys
            # (of a message as a value not translated), a string's
            # characters; of undefined none, of none, a number fails.
            if "json" in a.kinds:
                self._whole(a, "filter list")
            return replace(of("list", err=a.err or bool(a.kinds & {"json", "none"})), md=a.md)
        if (bound := map_attribute(e)) is not None and a.kinds \
                and (a.kinds <= {"msgs", "sel"} or _jsonish(a.restrict(a.kinds - {"msgs"}))
                     or a.kinds <= {"str", "none", "undefined"}):
            # Jinja's map of an attribute: per item of Python's iteration of
            # it (as list; of it false no items) Jinja's getitem of each
            # part (missing: undefined, with a default the default; of
            # undefined Jinja's error); a generator, translated as a list
            # only (see emit).  Of a message as a value (the messages, a
            # selection of them too: their dicts) its field read (as
            # selectattr's above); of one maybe a dict (its keys iterated)
            # not translated (see _whole).
            if "json" in a.kinds:
                self._whole(a, "filter map")
            md = max(a.md, self._escape(a), self._escape(of("msgs")) if _selection(a) else 0)
            for part in bound[0]:  # (an item's: by each part, see _md_key)
                if md and isinstance(part, str) and not hasattr(dict, part):
                    self.value_keys.add(part)
                md = _md_key(md) if isinstance(part, str) else md
            d = kwargs.get("default")  # (a message as a value too)
            md = md if d is None else max(md, d.md, self._escape(d))
            return replace(of("list", err=True), md=md)
        if map_filter(e) is not None and a.kinds & {"msgs", "sel"}:
            # (of the messages, a selection: each a message as a value, of
            # all its keys, see _whole)
            raise TemplateUnsupported("filter map of a message as a value")
        if map_filter(e) is not None and a.kinds and (_jsonish(a) or _chars(a.kinds)):
            # Jinja's map of a filter name: the filter of (Python's str of;
            # length, count: Jinja's length of) each item of Python's
            # iteration of it (as list; of it false no items: of none,
            # undefined too; an item a method: Python's str of it fails,
            # see P_jsv; of an item without a length Python's error, see
            # P_jlen); a generator, translated as a list only (see emit).
            if map_filter(e) in ("length", "count"):  # (of each item: no str of it)
                self._whole(a, "filter map")
            else:
                self._repr(a, "filter map")
            return of("list", err=a.err or bool(a.kinds & {"json", "list"}))
        if sort_options(e) is not None and a.kinds and (_jsonish(a) or _chars(a.kinds)):
            # Jinja's sort: Python's sorted of the items of its iteration
            # by the key (the attribute path's getitem; without
            # case_sensitive a string lowered): keys Python cannot order
            # fail (see P_jsort); a list.
            self._whole(a, "filter sort")
            return of("list", err=True)
        if unique_case(e) is not None and a.kinds and (_jsonish(a) or _chars(a.kinds)):
            # Jinja's unique: the items of Python's iteration of it (as
            # list) whose key (without case_sensitive a string's lower) no
            # item before had (Python's set: an unhashable item fails); a
            # generator, translated as a list only (see emit).
            self._whole(a, "filter unique")
            return of("list", err=True)
        if e.name == "groupby" and a.kinds & {"msg", "msgs"} and a.kinds != TOP.kinds:
            raise TemplateUnsupported("filter groupby of the messages")  # (see _whole)
        if groupby_args(e) is not None and a.kinds and (_jsonish(a) or _chars(a.kinds)):
            # Jinja's groupby: Python's sorted of the items of its iteration
            # by the attribute (without case_sensitive a string lowered;
            # keys Python cannot order fail, see P_jgroupby), its groups
            # (Python's tuples: iterated only, see lower)
            self._whole(a, "filter groupby")
            return of("list", err=True)
        if e.name == "groupby" and a.kinds:
            raise TemplateUnsupported("filter groupby")
        if e.name == "xmlattr" and a.kinds & {"msg", "msgs"} and a.kinds != TOP.kinds:
            raise TemplateUnsupported("filter xmlattr of a message")  # (see _whole)
        if xmlattr_args(e) is not None and a.kinds \
                and (_jsonish(a) or a.kinds <= SCALARS):
            # Jinja's xmlattr: per item of a dict (of another value Jinja's
            # error, see P_jxmlattr) the key and Python's str of the value
            # escaped (a Markup in it as is: not translated), a string.
            if a.msafe:
                raise TemplateUnsupported("filter xmlattr of a dict of a Markup")
            self._repr(a, "filter xmlattr", items=True)
            return of("str", err=True)
        if e.name == "xmlattr" and a.kinds:
            raise TemplateUnsupported("filter xmlattr")
        batch = batch_args(e)
        if e.name in ("batch", "slice") and a.kinds & {"msg", "msgs"} \
                and a.kinds != TOP.kinds:
            raise TemplateUnsupported(f"filter {e.name} of the messages")  # (see _whole)
        if batch is not None and a.kinds and (_jsonish(a) or _chars(a.kinds)):
            # Jinja's batch: lists of n items of Python's iteration of it
            # (the last filled up with fill, where given); slice: n lists of
            # its items in turn (the first len % n one longer, the others
            # filled up with fill, where given); a generator,
            # translated as a list only (see emit); a fill maybe none (no
            # fill) or undefined, a value of the tools, a message (see
            # _whole), maybe a Markup or holding one (its repr) not
            # translated.
            self._whole(a, f"filter {e.name}")
            fill = None if batch[1] is None else self.last[batch[1]]
            if fill is not None and (fill.kinds & {"none", "undefined", "json", "msg", "msgs"}
                                     or fill.md or fill.safe or fill.msafe):
                raise TemplateUnsupported(f"filter {e.name} with a fill maybe none, a "
                                          "message or a Markup")
            return of("list", err=True)
        if e.name in ("batch", "slice") and a.kinds:
            # (of another operand: a split's pieces, the messages, a value
            # of unknown kinds; other arguments)
            raise TemplateUnsupported(f"filter {e.name}")
        if e.name in _STR_FILTERS and not e.args and not e.kwargs and a.kinds \
                and a.kinds <= {"str", "undefined", "none", "bool", "int", "float"}:
            # Python's str.strip (str.upper, ...) of Jinja's string of it
            # (undefined: "").
            value = ANY
            if a.exact():
                value = _STR_FILTERS[e.name]("" if a.kinds == {"undefined"} else str(a.value))
            return of("str", value=value, err=a.err)
        if e.name in _STR_FILTERS and not e.args and not e.kwargs and a.kinds:
            # of any other value too (Python's str of a value of the tools,
            # of a container its repr, see P_jsv; of a method an error)
            self._repr(a, f"filter {e.name}")
            return of("str", err=True)
        if e.name == "wordcount" and not e.args and not e.kwargs and a.kinds:
            # Jinja's wordcount of its string (of any value, see the string
            # filter; beyond 2^31 - 1 the C's error, see P_wcount).
            if a.kinds <= {"str", "undefined", "none", "bool", "int", "float"} and a.exact():
                text = "" if a.kinds == {"undefined"} else str(a.value)
                return replace(const(do_wordcount(text)), err=a.err)
            if not a.kinds <= {"str", "undefined", "none", "bool", "int", "float"}:
                self._repr(a, "filter wordcount")
            return interval(0, 2**31 - 1, err=True)
        if e.name == "urlencode" and not e.args and not e.kwargs and a.kinds:
            # Jinja's urlencode of a string, a number, a bool, none: its str
            # quoted (urllib's, UTF-8; see P_urlq); of undefined "" (an
            # iterable of no items); of a list, a dict, a value of the tools
            # (a query string of its items) not translated.
            if not a.kinds <= {"str", "undefined", "none", "bool", "int", "float"}:
                return TOP  # (refused where translated: see emit)
            if a.exact():
                text = "" if a.kinds == {"undefined"} else str(a.value)
                return of("str", value=_url_quote(text), err=a.err)
            return of("str", err=a.err)
        if e.name in ("escape", "forceescape") and not e.args and not e.kwargs and a.kinds:
            # Jinja's escape (markupsafe's): of a Markup itself, else (and
            # forceescape's) a Markup of its str (see the string filter)
            # with & < > " ' escaped.
            if e.name == "escape" and markup_filter(e.operand):
                return a
            if e.name == "escape" and a.safe:  # (maybe a Markup: maybe escaped)
                raise TemplateUnsupported("filter escape of a safe string")
            if a.kinds <= {"str", "undefined", "none", "bool", "int", "float"}:
                if a.exact():
                    text = "" if a.kinds == {"undefined"} else str(a.value)
                    return of("str", value=str(_markup_escape(text)), err=a.err)
                return of("str", err=a.err)
            self._repr(a, f"filter {e.name}")
            return of("str", err=True)
        if e.name in ("string", "safe") and not e.args and not e.kwargs and a.kinds \
                and a.kinds <= {"str", "undefined", "none", "bool", "int", "float"}:
            # Jinja's string of it: Python's str (undefined: ""); safe's a
            # Markup of it.
            value = ANY
            if a.exact():
                value = "" if a.kinds == {"undefined"} else str(a.value)
            return replace(of("str", value=value, err=a.err), safe=e.name == "safe")
        if e.name in ("string", "safe") and not e.args and not e.kwargs and a.kinds:
            # of any other value a string too (of a value of the tools
            # Python's str, of a container its repr, see P_jsv; of a
            # method an error).
            self._repr(a, f"filter {e.name}")
            return replace(of("str", err=True), safe=e.name == "safe")
        if e.name == "items" and not e.args and not e.kwargs and a.kinds:
            # Jinja's items filter: a generator of a mapping's members (of
            # undefined none; else it fails when iterated); true (a for over
            # it: see Analysis._for, emit).
            self._whole(a, "filter items")
            return replace(of("json", err=a.err), truthy=True, gen=True)
        if e.name == "dictsort" and _jsonish(a):
            # Jinja's dictsort: a mapping's members sorted (else fails)
            self._whole(a, "filter dictsort")
            return of("json", err=True)
        ascii_ = json_options(e)
        if e.name == "tojson" and ascii_ is not None and a.kinds \
                and a.kinds <= {"str", "none", "int", "bool", "undefined"} \
                and (not ascii_ or a.exact() or "str" not in a.kinds):
            # transformers' tojson: json.dumps (of a scalar indent and
            # sort_keys change nothing; ensure_ascii only of a string); of
            # undefined an error.
            value = ANY
            if a.exact() and a.kinds != {"undefined"}:
                value = json.dumps(a.value, ensure_ascii=ascii_)
            return of("str", value=value, err=a.err or "undefined" in a.kinds)
        return TOP

    def _expr_Method(self, e: ir.Method, env: Env) -> V:
        """Python's str methods the translation knows (string_method):
        startswith, endswith (a bool), count, find, rfind, index, rindex
        (an int; index, rindex of none Python's ValueError), removeprefix,
        removesuffix, upper, lower, capitalize, title, swapcase, casefold,
        strip, lstrip,
        isspace, isalpha, isdecimal, isdigit, isnumeric, isalnum, isascii,
        islower, isupper, istitle (a bool, see str_class),
        rstrip, replace (a string), split
        (strs: its pieces, exact as a tuple). Of none, undefined: Jinja's
        error (calling an undefined attribute)."""
        a = self.expr(e.obj, env)
        args = [self.expr(x, env) for x in e.args]
        for x in e.kwargs.values():
            self.expr(x, env)
        if a.kinds == {"undefined"}:  # any method of undefined: Jinja's error
            return FAILS
        if e.name == "get" and (_jsonish(a) or "msg" in a.kinds):
            # (of a mapping lowered: see Lowering._get)
            return FAILS
        if e.name == "items" and not e.args and not e.kwargs and _jsonish(a):
            self._whole(a, "method items")
            return of("json", err=True)  # an object's members (else: fails)
        if e.name in ("keys", "values") and not e.args and not e.kwargs and _jsonish(a):
            self._whole(a, f"method {e.name}")
            return of("json", err=True)  # an object's keys, values (else: fails)
        kind = string_method(e)
        if kind is None or not stringish(a):
            return TOP
        if "str" not in a.kinds:  # of none
            return FAILS
        if e.name == "replace":
            # Python's str.replace: old, new strings, count an int (a bool
            # as one), else Python's TypeError (a value of the tools: by
            # its kind at the render).
            wants = [{"str"}, {"str"}, {"int", "bool"}][:len(args)]
            if any(not x.kinds & (k | {"json"}) for x, k in zip(args, wants)):
                return FAILS
            if any(x.kinds - k - {"none", "undefined", "json"} for x, k in zip(args, wants)):
                return TOP  # (see emit)
            err = a.err or a.kinds != {"str"} \
                or any(x.err or x.kinds != k and not x.kinds < k for x, k in zip(args, wants))
            if a.exact() and all(x.exact() for x in args):
                value = getattr(a.value, "replace")(*(x.value for x in args))
                return of("str", value=value, err=err)
            return of("str", err=err)
        err = a.err or any(x.err for x in args) or a.kinds != {"str"}
        if e.name == "join":  # (an item not a string: Python's TypeError)
            x = args[0]
            err = err or not x.kinds <= {"str", "slist"}
            if a.exact() and x.exact() and isinstance(a.value, str) and (
                    isinstance(x.value, str) or isinstance(x.value, tuple)
                    and all(isinstance(i, str) for i in x.value)):
                return of("str", value=a.value.join(x.value), err=err)
            return of("str", err=err)
        if e.name in ("partition", "rpartition"):  # (three pieces)
            sep = args[0].value  # (a constant: see string_method)
            assert isinstance(sep, str)
            if a.exact() and isinstance(a.value, str):
                return of(kind, value=getattr(a.value, e.name)(sep), err=err)
            return of(kind, err=err)
        if e.name == "splitlines":  # (maybe no pieces, see V.empty)
            keep = splitlines_keep(e)
            assert keep is not None
            if a.exact() and isinstance(a.value, str):
                return replace(of(kind, value=tuple(a.value.splitlines(keep)), err=err),
                               empty=True)
            return replace(of(kind, err=err), empty=True)
        if e.name in ("split", "rsplit"):  # (of whitespace: maybe no pieces, see V.empty)
            sep = args[0].value if args else None  # (a constant: see string_method)
            m = split_max(e)
            assert m is not None and (sep is None or isinstance(sep, str))
            if a.exact() and isinstance(a.value, str):
                pieces = getattr(a.value, e.name)(sep, m)
                return replace(of(kind, value=tuple(pieces), err=err),
                               empty=sep is None)
            return replace(of(kind, err=err), empty=sep is None)
        if e.name in ("index", "rindex"):  # (none: Python's ValueError)
            sub = args[0].value  # (a constant string: see string_method)
            if a.exact() and isinstance(a.value, str) and isinstance(sub, str) \
                    and sub not in a.value:
                return FAILS
            err = err or not (a.exact() and isinstance(a.value, str))
        if e.name in _PAD_METHODS or (e.name == "expandtabs" and args):
            # (a width, a tabsize never an int, a bool: Python's TypeError;
            # a value of the tools maybe one)
            if args[0].kinds and not args[0].kinds & {"int", "bool", "json"}:
                return FAILS
        if e.name in _PAD_METHODS:
            err = err or bool(args[0].kinds - {"int", "bool"})
            if not (args[0].exact() and isinstance(args[0].value, int)
                    and args[0].value <= LITERAL_MAX):
                return of(kind, err=err)  # (a wide one not folded)
        if e.name == "expandtabs" and args:  # (a tabsize not an int, a bool: TypeError)
            err = err or bool(args[0].kinds - {"int", "bool"})
            if not (args[0].exact() and isinstance(args[0].value, int)
                    and args[0].value <= LITERAL_MAX):
                return of(kind, err=err)  # (a wide one not folded)
        if e.name == "expandtabs" and a.exact() and isinstance(a.value, str):
            size = args[0].value if args else 8  # (exact: see above)
            if isinstance(size, int) and len(a.value.expandtabs(size).encode()) > LITERAL_MAX:
                return of(kind, err=err)  # (a long one not folded)
        if a.exact() and e.name in _CLASS_METHODS:  # (the C's class data)
            return of(kind, value=str_class(e.name, str(a.value)), err=err)
        if a.exact() and all(x.exact() for x in args):
            # (upper, lower, capitalize, title: the C's case data, see case)
            if e.name in _CASE_METHODS:
                value = _CASE_METHODS[e.name](str(a.value))
            else:
                value = getattr(a.value, e.name)(*(x.value for x in args))
            return of(kind, value=tuple(value) if kind == "strs" else value, err=err)
        return of(kind, err=err)

    def _expr_MacroCall(self, e: ir.MacroCall, env: Env) -> V:
        """Its output: a string, failing if every path of the body fails,
        maybe failing if an expression in it may (its arguments evaluated
        at the call: operands)."""
        if id(e) in self.first:  # (evaluated already: see _first)
            return self.first[id(e)]
        args = [self.expr(x, env) for x in e.args]
        self.captures.append([])
        end = self.macro_end = self.block(e.body, dict(env))
        seen = self.captures.pop()
        if self.captures:
            self.captures[-1] += seen
        if end is None:
            return FAILS
        return of("str", err=any(v.err for v in args + seen))

    def _expr_FnCall(self, e: ir.FnCall, env: Env) -> V:
        """Its output: a string, maybe failing.  The function's body is
        analyzed (to a fixpoint) with each parameter the join of the
        arguments of its calls: a value as of the tools (a list, a dict,
        a message as a value: see _escape), maybe undefined."""
        fn = e.macro
        args = [self.expr(x, env) for x in e.args]
        new = [replace(of("json", *(("undefined",) if "undefined" in v.kinds else ())),
                       md=max(self._escape(v), v.md), safe=v.safe) for v in args]
        old = self.params.get(fn)
        if old is not None:
            new = [a.join(b) for a, b in zip(old, new)]
        if new != old:
            self.params[fn] = new
            self.changed.add(fn)
        if fn not in self.running:
            self.running.add(fn)
            saved = self.loops, self.captures
            self.loops, self.captures = [], []
            while fn in self.changed:
                self.changed.discard(fn)
                self.block(fn.body, {})
            self.loops, self.captures = saved
            self.running.discard(fn)
        return of("str", err=True)

    def _expr_Param(self, e: ir.Param, env: Env) -> V:
        return self.params[e.macro][e.index]

    def _items(self, exprs: list[ir.Expr], env: Env) -> list[V]:
        """The values of a literal's items; a generator (| items as a value)
        as an item not translated: an item's value lost its flag, so its
        iteration (see emit) would not be refused."""
        items = [self.expr(x, env) for x in exprs]
        if any(v.gen for v in items):
            raise TemplateUnsupported("a generator (| items as a value) as an item of a literal")
        return items

    def _expr_List(self, e: ir.List, env: Env) -> V:
        """A list literal: of strings (none, undefined) kind slist, else
        list."""
        items = self._items(e.items, env)
        if any(v.fails() for v in items):  # (each item evaluated: Jinja's error)
            return FAILS
        if all(v.kinds and v.kinds <= {"str", "none", "undefined"} for v in items):
            return of("slist", err=any(v.err for v in items))
        # (an item a message, a list of them: 1; by an int their items)
        md = max([self._escape(*items), *(v.md for v in items)])
        if md and e.kept:  # (a message as a value: of the iteration only)
            raise TemplateUnsupported("loop.changed of a message as a value")
        return replace(of("list", err=any(v.err for v in items)), md=md)

    def _expr_Dict(self, e: ir.Dict, env: Env) -> V:
        """A dict literal: a value as of the tools (json)."""
        items = self._items([x for _, x in e.items], env)
        if any(v.fails() for v in items):  # (each value evaluated: Jinja's error)
            return FAILS
        md = max([self._escape(*items), *(v.md for v in items)])
        md = min(md + 1, _MD_DEEP) if md else 0
        return replace(of("json", err=any(v.err for v in items)), md=md)

    def _expr_DictOf(self, e: ir.DictOf, env: Env) -> V:
        """``dict(base, k=a, ...)``: a dict (json) of base's members (a
        message as a value: its fields) and the keyword arguments; of base
        a list (Python's pairs) not translated, of another value (also
        undefined: Jinja's error of its keys) the render fails."""
        base = self.expr(e.base, env)
        if base.kinds & {"slist", "list", "msgs", "strs", "sel", "range"}:
            raise TemplateUnsupported("dict of a list")
        if base.gen:  # (| items: its pairs)
            raise TemplateUnsupported("dict of a generator")
        items = self._items([x for _, x in e.items], env)
        if base.fails() or any(v.fails() for v in items):  # (Jinja's error)
            return FAILS
        md = max([self._escape(*items), *(v.md for v in items)])
        md = min(md + 1, _MD_DEEP) if md else 0  # (a message held by a key)
        md = max(md, base.md, self._escape(base))  # (base's members: its)
        err = base.err or any(v.err for v in items) or not base.kinds <= {"json", "msg"}
        return replace(of("json", err=err or "json" in base.kinds), md=md)

    def _expr_Namespace(self, e: ir.Namespace, env: Env) -> V:
        values = [self.expr(x, env) for _, x in e.attrs]
        # (each attribute evaluated: one that always fails Jinja's error)
        return FAILS if any(v.fails() for v in values) else TOP

    # --- statements ----------------------------------------------------

    def block(self, stmts: list[ir.Stmt], env: Env | None) -> Env | None:
        if env is None:
            return None
        for i, s in enumerate(stmts):
            after = getattr(self, f"_stmt_{type(s).__name__}")(s, env)
            if after is None:  # the rest never runs
                self.dead += 1
                self.block(stmts[i + 1:], env)
                self.dead -= 1
                return None
            env = after
        return env

    def _stmt_Text(self, s: ir.Text, env: Env) -> Env | None:
        return env

    def _stmt_Out(self, s: ir.Out, env: Env) -> Env | None:
        after, v = self._first(s.expr, env)
        if after is None:
            return None
        self._repr(v, "output")
        return None if v.fails() else after

    def _first(self, e: ir.Expr, env: Env) -> tuple[Env | None, V]:
        """*e* evaluated, the macro calls Jinja evaluates in it first (see
        ir.first_calls) before the rest, the rest in the state after it: its
        body's end (a namespace attribute set in it holds after it; the
        body's own symbols are its own, see lower); the state after *e*
        (None: the call fails), its value."""
        calls = ir.first_calls(e)  # (each in the state after the one before)
        after = env
        try:
            for call in calls:
                v = self.expr(call, after)
                if v.fails() or self.macro_end is None:
                    return None, v
                after = dict(self.macro_end)
                self.first[id(call)] = v
            return after, self.expr(e, after)
        finally:
            for call in calls:
                self.first.pop(id(call), None)

    def _stmt_Raise(self, s: ir.Raise, env: Env) -> Env | None:
        if self.captures:  # a macro's call may fail
            self.captures[-1].append(FAILS)
        return None

    def _stmt_UnsupportedStmt(self, s: ir.UnsupportedStmt, env: Env) -> Env | None:
        return env  # refused when translated

    def _stmt_Set(self, s: ir.Set, env: Env) -> Env | None:
        env = dict(env)
        if isinstance(s.expr, ir.Namespace):
            # A namespace known by its namespace() call (one set again, the
            # old one maybe held by another variable: another one); of the
            # call run again (in a for) a new one, its attributes those of
            # this run only (after evaluating them).
            attrs = [(key, self.expr(x, env)) for key, x in s.expr.attrs]
            if any(v.fails() for _, v in attrs):  # (one always fails: Jinja's error)
                self.values[s.expr] = FAILS
                return None
            for k in [k for k in env if isinstance(k, tuple) and len(k) == 2 and k[0] is s.expr]:
                del env[k]
            for key, v in attrs:
                env[(s.expr, key)] = v
            self.values[s.expr] = env[s.sym] = of("ns", value=s.expr)
        else:
            after, v = self._first(s.expr, env)
            if after is None:
                return None
            env = after
            if s.sym.name in self.as_values and v.kinds & {"msg", "msgs"}:
                # (a dict of its fields, a list of theirs)
                self._escape(v)
                kinds = (v.kinds - {"msg", "msgs"}) | {"json" if k == "msg" else "list"
                                                       for k in v.kinds & {"msg", "msgs"}}
                v = replace(v, kinds=frozenset(kinds), value=ANY, md=max(v.md, 1))
            if v.fails():
                return None
            env[s.sym] = v
        return env

    def _stmt_SetAttr(self, s: ir.SetAttr, env: Env) -> Env | None:
        ns = self.read(s.sym, env) if s.sym is not None else TOP
        old = self.values.get(s)
        self.values[s] = ns if old is None else old.join(ns)  # what it sets in
        first, value = self._first(s.expr, env)
        if first is None or value.fails():
            return None
        env = dict(first)
        if ns.kinds == {"ns"} and ns.value is not ANY:
            env[(ns.value, s.attr)] = value
        else:  # maybe any namespace: its attribute is not known any more
            for key in env:
                if isinstance(key, tuple) and key[0] != "path" and key[1] == s.attr:
                    env[key] = TOP
        return env

    def _join(self, envs: list[Env | None]) -> Env | None:
        """The state after any of *envs* (None: not reached)."""
        live = [x for x in envs if x is not None]
        if not live:
            return None
        out = {}
        for key in set().union(*live):
            if _is_path(key):  # a test's outcome: known after all of them
                if all(key in x for x in live):
                    out[key] = frozenset().union(*(x[key] for x in live))
                continue
            values = [x[key] if key in x else self._start(key, x) for x in live]
            v = values[0]
            for w in values[1:]:
                v = v.join(w)
            out[key] = v
        return out

    def _start(self, key, env: Env) -> V:
        """The value of *key* not set in *env*."""
        if isinstance(key, ir.Sym):
            return self.read(key, env)
        return UNDEFINED  # an attribute the namespace does not have

    def _stmt_If(self, s: ir.If, env: Env) -> Env | None:
        outs = []
        for test, body in s.branches:
            after, v = self._first(test, env)  # (a macro call in it first: see _first)
            t = v.truth()
            if after is None or v.fails():  # the rest is not reached
                return self._join(outs)
            env = after
            # (both narrowed before the body: of what the test just evaluated)
            then = self._narrow(env, test, True) if t is not False else None
            orelse = self._narrow(env, test, False) if t is not True else None
            if then is not None:
                outs.append(self.block(body, then))
            if orelse is None:  # the rest is not taken
                return self._join(outs)
            env = orelse
        outs.append(self.block(s.orelse, dict(env)))
        return self._join(outs)

    def _narrow(self, env: Env, test: ir.Expr, outcome: bool) -> Env:
        """*env* where *test*'s truth value is *outcome*: a test of a
        variable or of a path (an item of the messages, of a for's message)
        narrows its kinds; evaluated, the operand did not fail (nor will
        it: the same value)."""
        env = dict(env)
        while isinstance(test, ir.Not):
            test, outcome = test.operand, not outcome
        if isinstance(test, ir.And if outcome else ir.Or):  # both operands have it
            return self._narrow(self._narrow(env, test.left, outcome), test.right, outcome)
        if isinstance(test, ir.Compare) and len(test.ops) == 1 \
                and test.ops[0][0] in ("in", "notin") and isinstance(test.left, ir.Const) \
                and isinstance(test.left.value, str) and self._field(test.left.value):
            # A field in a message: it is defined; not in a for's message
            # (in range): undefined.
            right = test.ops[0][1]
            path = _path(right, self._field)
            outcome = outcome == (test.ops[0][0] == "in")
            if path is not None and (outcome or isinstance(right, ir.Item)):
                kinds = passing("defined", outcome)
                path += (test.left.value,)
                env[path] = env.get(path, kinds) & kinds
            return env
        if isinstance(test, ir.Name) and outcome:  # truthy: not none, not undefined
            kinds = passing("none", False) & passing("defined", True)
            env[test.sym] = replace(self.read(test.sym, env).restrict(kinds), err=False)
            return env
        if not isinstance(test, ir.Test) or test.args or test.kwargs:
            return env
        try:
            kinds = passing(test.name, outcome)
        except KeyError:  # a test the analysis does not know
            return env
        x = test.operand
        if isinstance(x, ir.CondExpr):  # (a get) as of either branch where its test holds
            return self._narrow_cond(env, test, x, kinds, outcome)
        if isinstance(x, ir.Name):  # (evaluated: it did not fail)
            env[x.sym] = replace(self.read(x.sym, env).restrict(kinds), err=False)
        path = _path(x, self._field)
        if path is not None:
            env[path] = env.get(path, kinds) & kinds
        return env

    def _narrow_cond(self, env: Env, test: ir.Test, x: ir.CondExpr, kinds: frozenset,
                     outcome: bool) -> Env:
        """*env* where *test* of ``a if c else b`` (*x*, just evaluated) has
        *outcome*: where c holds and the test of a has it, or c does not and
        the test of b has it (a branch whose value (as evaluated) has none
        of *kinds* (passing it as *outcome*), or that c rules out: not
        reached)."""
        t = self.last.get(x.test, TOP).truth()
        live: list[Env] = []
        for holds, y in ((True, x.then), (False, x.else_)):
            v = self.last.get(y)
            if t is (not holds) or v is not None and not v.fails() and not v.kinds & kinds:
                continue
            live.append(self._narrow(self._narrow(env, x.test, holds),
                                     replace(test, operand=y), outcome))
        for key in {k for o in live for k in o if isinstance(k, ir.Sym) and k not in env}:
            if not all(key in o for o in live):  # (narrowed in one only: not narrowed,
                for o in live:                   # not read to join it)
                    o.pop(key, None)
        out = self._join(list(live))
        return env if out is None else out  # (neither: not reached, as before)

    def _stmt_For(self, s: ir.For, env: Env) -> Env | None:
        it = self.expr(s.iter, env)
        if it.fails():
            return None
        if "json" in it.kinds:  # (maybe a dict: its keys)
            self._whole(it, "a for")
        if it.kinds == {"undefined"} or it.kinds == {"sel"} and it.value == ():  # no items
            return env
        if it.kinds == {"none"}:  # not iterable: fails (of a selection: no items)
            return env if s.selected else None
        if it.kinds == {"range"} and it.lo > it.hi:  # no items
            return env
        local = set(s.locals)

        def own(k) -> bool:  # the body's symbols, what it knows of its message
            return k in local or _is_path(k) and k[1] is s

        def outside(x: Env | None) -> Env | None:  # end with it
            return None if x is None else {k: v for k, v in x.items() if not own(k)}

        head = env
        rounds = 0
        while True:
            rounds += 1
            self.loops.append(_Loop())
            body: Env | None = {k: v for k, v in head.items() if not own(k)}
            skip: Env | None = None  # an item the test does not pass
            if s.test is not None and body is not None:
                v = self.expr(s.test, body)
                t = v.truth()
                if v.fails():  # an item fails: no item, else no end
                    body = None
                else:
                    skip = self._narrow(body, s.test, False) if t is not True else None
                    body = self._narrow(body, s.test, True) if t is not False else None
            end = None if body is None else self.block(s.body, body)
            loop = self.loops.pop()
            new = self._join([head] + [outside(x) for x in [end, skip, *loop.continues]])
            if new is not None and rounds > _ROUNDS:  # an int still growing: unbounded
                new = {k: self._widen(k, head[k], v, env, s, it)
                       if k in head and not _is_path(k) else v for k, v in new.items()}
            if new == head:
                return self._join([head] + [outside(x) for x in loop.breaks])
            assert new is not None  # (a join with head)
            head = new

    def _widen(self, key, old: V, new: V, entry: Env, s: ir.For, it: V) -> V:
        """*key*'s value at the head of for *s* (entered with *entry*, over
        *it*), *new* after another round: unbounded where it still grows,
        unless an induction variable (see _induction): it changes by at most
        its step per iteration, for at most MAX_MESSAGES iterations."""
        v = old.widen(new)
        if v == old or not isinstance(key, tuple):  # unchanged; a variable, not an attribute
            return v
        step = self._induction(s, key) if "int" in v.kinds and it.kinds == {"msgs"} else None
        start = entry[key] if key in entry else self._start(key, entry)
        if step is None or "int" not in start.kinds:
            return v
        lo, hi = start.lo + step[0] * MAX_MESSAGES, start.hi + step[1] * MAX_MESSAGES
        return replace(v, lo=max(v.lo, lo), hi=min(v.hi, hi))

    def _induction(self, s: ir.For, key) -> tuple[int, int] | None:
        """The change per iteration of for *s* of namespace attribute *key*
        if a basic induction variable: every set of it in the body (none in
        a nested for) is ``ns.a + c``, ``c + ns.a`` or ``ns.a - c`` (c a
        constant int): [the sum of the negative c, the sum of the positive];
        else None (also where a macro called in it may set it: its sets are
        not counted).  (Sets on no path add 0: the sums bound every path.)"""
        lo = hi = 0

        def ours(ns: V | None) -> bool | None:  # sets in key's namespace (None: maybe)
            if ns is None or ns.kinds != {"ns"} or ns.value is ANY:
                return None
            return ns.value == key[0]

        def visit(stmts: list[ir.Stmt], nested: bool) -> bool:
            nonlocal lo, hi
            for x in stmts:
                if isinstance(x, ir.If):
                    if not all(visit(b, nested) for _, b in x.branches) \
                            or not visit(x.orelse, nested):
                        return False
                elif isinstance(x, ir.For):
                    if not visit(x.body, True):
                        return False
                elif isinstance(x, ir.SetAttr) and x.attr == key[1] and x.sym is not None \
                        and x in self.values:
                    mine = ours(self.values[x])
                    if mine is False:
                        continue
                    c = _step(x.expr, key[1], lambda e: ours(self.values.get(e)))
                    if mine is None or nested or c is None:
                        return False
                    lo, hi = lo + min(c, 0), hi + max(c, 0)
            return True

        own = set(ir.walk(s.body))
        if any(isinstance(x, ir.SetAttr) and x not in own and x.attr == key[1]
               and ours(self.values.get(x)) is not False for x in _with_macros(s.body)):
            return None  # (a macro called in it may set it: its sets not counted)
        return (lo, hi) if visit(s.body, False) else None

    def _stmt_Break(self, s: ir.Break, env: Env) -> Env | None:
        if not self.dead:
            self.loops[-1].breaks.append(env)
        return None

    def _stmt_Continue(self, s: ir.Continue, env: Env) -> Env | None:
        if not self.dead:
            self.loops[-1].continues.append(env)
        return None


def _step(e: ir.Expr, attr: str, ours) -> int | None:
    """c if *e* is ``ns.attr + c``, ``c + ns.attr`` or ``ns.attr - c`` (as
    -c; c a constant int, ns of the namespace: *ours* of the name true)."""
    if not isinstance(e, ir.BinOp) or e.op not in ("add", "sub"):
        return None

    def own(x: ir.Expr) -> bool:
        return isinstance(x, ir.Getattr) and x.attr == attr and isinstance(x.obj, ir.Name) \
            and ours(x.obj) is True

    def number(x: ir.Expr) -> int | None:
        ok = isinstance(x, ir.Const) and type(x.value) is int
        return x.value if ok else None

    right, left = number(e.right), number(e.left)
    if own(e.left) and right is not None:
        return right if e.op == "add" else -right
    if e.op == "add" and own(e.right) and left is not None:
        return left
    return None


def _path(e: ir.Expr, is_field: Callable[[str], bool]) -> tuple | None:
    """*e*'s key in the environment if a path: the messages, a for's
    message, an item of one of them by a constant key (its value the same
    until the for's next message), else None."""
    if isinstance(e, ir.Messages):
        return ("path", "msgs")
    if isinstance(e, ir.Item):
        return ("path", e.loop)
    if isinstance(e, ir.Getattr):
        key = e.attr if is_field(e.attr) else ("attr", e.attr)  # (a field: either)
    elif isinstance(e, ir.Getitem) and _key(e.key) is not None and not e.of_filter:
        key = _key(e.key)  # (| first, | last: not x[0], x[-1] of none, undefined)
    else:
        return None
    obj = _path(e.obj, is_field)
    return None if obj is None else obj + (key,)


def _key(e: ir.Expr) -> str | int | None:
    """*e*'s value if a constant str or int (-1: a negated one)."""
    if isinstance(e, ir.Neg):
        k = _key(e.operand)
        return -k if isinstance(k, int) else None
    if isinstance(e, ir.Const) and isinstance(e.value, (str, int)) \
            and not isinstance(e.value, bool):
        return e.value
    return None


def _is_path(key) -> bool:
    return isinstance(key, tuple) and key[0] == "path"


_BINOPS = {"add": "+", "sub": "-", "mul": "*", "div": "/", "floordiv": "//", "mod": "%",
           "pow": "**"}
# Filters of a Markup that give none (autoescape off)
# A message as a value held this deep or deeper (see V.md): its count of
# dicts around it bounded (the analysis' fixpoint).
_MD_DEEP = 4


def _selection(v: V) -> bool:
    """*v* maybe a selection of the messages (not one known empty)."""
    return "sel" in v.kinds and not (v.kinds == {"sel"} and v.value == ())


def _md_key(md: int) -> int:
    """V.md of an item by a string key of a value of V.md *md*: of a
    message (a list of them) a field, of a dict holding one one less."""
    return md if md == _MD_DEEP else max(md - 1, 0)


# Filters whose value is a Markup (whatever their operand's)
_MARKUP = frozenset({"safe", "escape", "forceescape"})
_NO_MARKUP = frozenset({"length", "join", "tojson", "int", "float", "replace",
                        "wordcount", "urlencode"})


def _value_children(e: ir.Expr) -> list[ir.Expr]:
    """The expressions *e*'s value may come from (a Markup of: see
    Analysis._of_safe): not a test's, a key's, an argument's."""
    if isinstance(e, ir.CondExpr):
        return [e.then, e.else_]
    if isinstance(e, (ir.Getitem, ir.Getattr, ir.Method)):
        return [e.obj]
    if isinstance(e, ir.Filter):
        return [e.operand]
    if isinstance(e, (ir.And, ir.Or, ir.BinOp)):
        return [e.left, e.right]
    if isinstance(e, (ir.Compare, ir.Test, ir.Not, ir.MacroCall, ir.FnCall)):
        return []
    return _children(e)


def _children(e: ir.Expr) -> list[ir.Expr]:
    """The expressions *e* holds directly (not a macro's body)."""
    out: list[ir.Expr] = []

    def add(x: object) -> None:
        if isinstance(x, ir.Expr):
            out.append(x)
        elif isinstance(x, (list, tuple)):
            for y in x:
                add(y)
        elif isinstance(x, dict):
            for y in x.values():
                add(y)

    for f in fields(e):
        if f.name != "body":
            add(getattr(e, f.name))
    return out


def _operands(e: ir.Expr) -> list[ir.Expr]:
    """The operands evaluated before *e* (each time): it fails where one does."""
    if isinstance(e, (ir.Getattr, ir.Neg, ir.Not)):
        return [e.obj if isinstance(e, ir.Getattr) else e.operand]
    if isinstance(e, ir.Getitem):
        if isinstance(e.key, ir.Slice):  # (Python's subscript: its bounds evaluated)
            return [e.obj] + [x for x in (e.key.start, e.key.stop, e.key.step) if x is not None]
        return [e.obj, e.key]
    if isinstance(e, ir.BinOp):
        return [e.left, e.right]
    if isinstance(e, ir.Compare):  # (a chain's later ones maybe not)
        return [e.left, e.ops[0][1]]
    if isinstance(e, (ir.And, ir.Or, ir.CondExpr)):
        return [e.left if not isinstance(e, ir.CondExpr) else e.test]
    if isinstance(e, (ir.Test, ir.Filter)):
        return [e.operand, *e.args, *e.kwargs.values()]
    if isinstance(e, ir.Method):
        return [e.obj, *e.args, *e.kwargs.values()]
    if isinstance(e, (ir.MacroCall, ir.FnCall)):
        return list(e.args)
    return []


def values_add(kinds: list[frozenset[str]]) -> bool:
    """Whether a + b + ... of operands of *kinds* is of values of the tools
    by their kinds at the render (see P_jadd): each a value, or one maybe a
    value and any maybe an int, a bool or a list (also strings, none: of a
    conditional, a get; of strings only: joined, see the string rule)."""
    union = frozenset().union(*kinds)
    return union <= {"json", "list", "slist", "undefined", "int", "bool", "none", "str"} \
        and (all("json" in k for k in kinds)
             or "json" in union and bool(union & {"int", "bool", "list", "slist"}))


def _defined(a: V) -> V:
    """*a* as an operand of arithmetic: undefined fails (Jinja's Undefined
    has no operators), any other value it may have kept."""
    if "undefined" not in a.kinds:
        return a
    return a.restrict(a.kinds - {"undefined"}).failing()


# Python's TypeError of a <op> b by their kinds (see _type_error).
_TYPED_OPS = frozenset({"add", "sub", "mul", "mod", "floordiv", "pow"})
_NUMBERS = frozenset({"int", "bool", "float"})
_LISTS = frozenset({"list", "slist", "strs", "msgs"})
_TYPED_KINDS = _NUMBERS | _LISTS | {"str", "none", "msg"}  # (sel, range: maybe a list after | list)


def _type_error(op: str, a: V, b: V) -> bool:
    """``a <op> b`` (an arithmetic operator of _TYPED_OPS, an order) surely
    Python's TypeError: of every pair of their kinds (all of them known
    ones: a value of the tools, a namespace, ... may be anything).  A
    string's ``%`` is its format, not a TypeError."""
    if not a.kinds or not b.kinds or not a.kinds | b.kinds <= _TYPED_KINDS:
        return False
    return all(_pair_type_error(op, x, y) for x in a.kinds for y in b.kinds)


def _pair_type_error(op: str, x: str, y: str) -> bool:
    """``a <op> b`` of an a of kind *x*, a b of kind *y* Python's TypeError."""
    if x in _NUMBERS and y in _NUMBERS:
        return False
    if op == "add" or op in _ORDERS:  # (a + b, a < b of strings, of lists)
        return not (x == y == "str" or x in _LISTS and y in _LISTS)
    if op == "mul":  # (a repetition of a string, a list by an int)
        return not ({x, y} & {"int", "bool"} and {x, y} & ({"str"} | _LISTS))
    return not (op == "mod" and x == "str")  # (sub, floordiv, pow: of numbers only)


# Kinds surely not a number: unary - of them Python's (Jinja's) error.
_NOT_NUMBERS = frozenset({"str", "none", "undefined", "list", "slist", "strs", "msgs", "msg",
                          "sel", "range"})


def _numeric(a: V) -> V:
    """*a* as an operand of arithmetic: a bool Python's int 1 / 0 (its
    interval), any other value itself."""
    if a.kinds != {"bool"}:
        return a
    if isinstance(a.value, bool):
        return interval(int(a.value), int(a.value), a.err)
    return interval(0, 1, a.err)


def _int(a: V, args: list[V], kwargs: dict[str, V]) -> V:
    """Jinja's int (do_int: Python's int of a string in the base, else of
    any value; failing, of its float; failing, the default): of a known
    value folded, of an int itself, of a bool 0 or 1, of a string (or
    none: 0), a value of the tools (also maybe an int, a bool) at run time
    without arguments or of a constant default of 32 bits an int (beyond 32
    bits, see emit: the C's error); of
    undefined it fails (Jinja's Undefined has no int)."""
    params = ("default", "base")
    if len(args) > len(params) or not set(kwargs) <= set(params[len(args):]):
        return FAILS  # (Python's TypeError of the call)
    given = dict(zip(params, args)) | kwargs
    if any(x.err or not x.exact() or "undefined" in x.kinds for x in given.values()):
        return TOP  # (an argument known only at run time, undefined: not translated)
    if a.kinds == {"undefined"}:
        return FAILS
    if a.exact():
        opts: dict = {k: x.value for k, x in given.items()}  # (any value: Jinja's)
        value = do_int(a.value, **opts)
        return replace(const(value), err=a.err)
    if a.kinds == {"int"}:
        return interval(a.lo, a.hi, a.err)
    if a.kinds == {"bool"}:
        return interval(0, 1, a.err)
    # (a default: a constant int, at run time the default where no int is
    # read, see P_toint)
    d = given["default"].value if "default" in given else 0
    lo, hi = -(2**31 - 1), 2**31 - 1
    if set(given) <= {"default"} and type(d) is int and lo <= d <= hi:
        if "str" in a.kinds and a.kinds <= {"str", "none", "undefined"}:
            return interval(lo, hi, err=True)
        if "json" in a.kinds and a.kinds <= {"json", "str", "none", "undefined", "int", "bool"}:
            return interval(lo, hi, err=True)  # (a value of the tools: P_jtoint)
    return TOP


def _float(a: V, args: list[V], kwargs: dict[str, V]) -> V:
    """Jinja's float (do_float: Python's float of the value, failing the
    default): of a known value folded; of a value of the tools (also maybe
    another value built at render time) without a default or of a constant
    default (see float_default) a value (see emit); else not translated (a
    float known only at the render)."""
    if len(args) > 1 or not set(kwargs) <= {"default"} or "default" in kwargs and args:
        return FAILS  # (Python's TypeError of the call)
    given = dict(zip(("default",), args)) | kwargs
    if not a.exact() and "json" in a.kinds and (not given or float_default(given["default"])):
        return of("json", err=True)  # (a value of the tools: see P_jfloat)
    if not a.exact() or a.kinds == {"undefined"} \
            or any(x.err or not x.exact() for x in given.values()):
        return TOP
    opts: dict = {k: x.value for k, x in given.items()}  # (any value: Jinja's)
    try:
        value = do_float(a.value, **opts)
    except OverflowError:  # (an int beyond a float's range: Python's error)
        return TOP
    if isinstance(value, float) and not math.isfinite(value):
        return TOP  # (inf, nan: not translated)
    return replace(const(value), err=a.err)


def float_default(d: V) -> bool:
    """Whether *d* is a default of float at run time (see P_jfloat): a
    constant int of 32 bits or a finite float."""
    v = d.value
    if not d.exact() or d.err:
        return False
    if type(v) is int:
        return abs(v) <= 2**31 - 1
    return type(v) is float and math.isfinite(v)


def _round(a: V, args: list[V], kwargs: dict[str, V]) -> V:
    """Jinja's round (do_round: Python's round of the value to the
    precision, else math's ceil / floor of it): of a known value folded
    (its error Python's); its arguments known, the method common, the
    precision at least 0: of an int itself, of a bool 0 or 1, of a value of
    the tools (also maybe another value built at render time) a value (see
    emit); else not translated."""
    names = ("precision", "method")
    if len(args) > 2 or not set(kwargs) <= set(names) \
            or any(n in kwargs for n in names[:len(args)]):
        return FAILS  # (Python's TypeError of the call)
    given = dict(zip(names, args)) | kwargs
    if any(x.err or not x.exact() for x in given.values()):
        return TOP
    opts: dict = {k: x.value for k, x in given.items()}
    if a.exact():
        if not isinstance(a.value, (int, float)):  # (a bool an int)
            return FAILS  # (Python's TypeError: no __round__; undefined too)
        try:
            value = do_round(a.value, **opts)
        except Exception:  # noqa: BLE001 (Python's error of any value, method)
            return FAILS
        if isinstance(value, float) and not math.isfinite(value):
            return TOP  # (inf, nan: not translated)
        return replace(const(value), err=a.err)
    precision = opts.get("precision", 0)
    if opts.get("method", "common") != "common" or not isinstance(precision, int) \
            or precision < 0:
        return TOP
    if a.kinds == {"int"}:
        return a  # (Python's round of an int: itself)
    if a.kinds == {"bool"}:
        return interval(0, 1, a.err)
    if "json" in a.kinds:
        return of("json", err=True)  # (see P_jround)
    return TOP


_ORDERS: dict[str, Callable[[Any, Any], bool]] = {
    "lt": operator.lt, "lteq": operator.le, "gt": operator.gt, "gteq": operator.ge}


def _number(value: object) -> int | float:
    assert isinstance(value, (int, float))  # (of kind int, float, bool: exact)
    return value


def _floating(op: str, a: V, b: V) -> bool:
    """``a <op> b`` of known numbers (ints, bools, floats) with a float
    or of ``/`` (Python's: a float): folded (see _arith)."""
    return op in _ARITH and a.exact() and b.exact() \
        and a.kinds | b.kinds <= {"int", "bool", "float"} \
        and ("float" in a.kinds | b.kinds or op == "div")


_ARITH: dict[str, Callable[[int | float, int | float], int | float]] = {
    "add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b, "floordiv": lambda a, b: a // b, "mod": lambda a, b: a % b}


def _arith(op: str, a: object, b: object, err: bool) -> V:
    """Python's ``a <op> b`` of known numbers: by 0 it fails; inf, nan,
    an int beyond a float's range (Python's OverflowError) not translated."""
    try:
        value = _ARITH[op](_number(a), _number(b))
    except ZeroDivisionError:
        return FAILS
    except OverflowError:  # (an int beyond a float's range: Python's error)
        return TOP
    if isinstance(value, float) and not math.isfinite(value):
        return TOP
    return replace(const(value), err=err)


def _times(x: float, y: float) -> float:
    """x * y of interval ends (an infinite end times 0: 0)."""
    return 0 if x == 0 or y == 0 else x * y


def _mod(a: V, b: V, err: bool) -> V:
    """``a % b`` of ints: Python's (the sign of b); of b 0 it fails."""
    if isinstance(a.value, int) and isinstance(b.value, int) and b.value != 0:
        return interval(a.value % b.value, a.value % b.value, err)
    if b.lo > 0:  # in [0, b)
        return interval(0, b.hi - 1 if a.lo < 0 else min(a.hi, b.hi - 1), err)
    if b.hi < 0:  # in (b, 0]
        return interval(b.lo + 1 if a.hi > 0 else max(a.lo, b.lo + 1), 0, err)
    return interval(min(0, b.lo + 1), max(0, b.hi - 1), True)  # b maybe 0


_REPEAT_FOLD = 4096  # (a known string repetition folded up to it)


def _floordiv(a: V, b: V, err: bool) -> V:
    """``a // b`` of ints: Python's (toward minus infinity); of b 0 it
    fails.  Of an int b not 0 its magnitude at most a's."""
    if isinstance(a.value, int) and isinstance(b.value, int) and b.value != 0:
        return interval(a.value // b.value, a.value // b.value, err)
    m = max(abs(a.lo), abs(a.hi))
    return interval(-m, m, err or b.lo <= 0 <= b.hi)


_POW_BITS = 14000  # (Python's str of an int: at most 4300 digits)


def _pow(a: V, b: V, err: bool) -> V:
    """``a ** b`` of ints: Python's int of b >= 0 (of b maybe negative
    Python's float: unknown).  Known ones folded (of a result within
    _POW_BITS, bounded by a's bits; Python's str of it: at most 4300
    digits); else of magnitude at most max(|a|) ** max(b)."""
    if b.lo < 0:
        return TOP
    if isinstance(a.value, int) and isinstance(b.value, int) \
            and (abs(a.value) <= 1 or b.value * abs(a.value).bit_length() <= _POW_BITS):
        return interval(a.value ** b.value, a.value ** b.value, err)
    m = max(abs(a.lo), abs(a.hi))
    if m <= 1:
        big = 1.0
    elif b.hi > 64 or b.hi * math.log2(m) > 64:  # (of m >= 2: beyond 64 bits)
        big = math.inf
    else:
        big = m ** b.hi
    return interval(0 if a.lo >= 0 else -big, big, err)


def replace_args(e: ir.Filter) -> tuple[ir.Expr, ir.Expr, ir.Expr | None] | None:
    """The arguments of Jinja's replace filter *e* bound as its signature
    binds them (old, new, count=None), else None."""
    names = ("old", "new", "count")
    if len(e.args) > 3 or any(k not in names[len(e.args):] for k in e.kwargs):
        return None
    bound = dict(zip(names, e.args)) | e.kwargs
    if "old" not in bound or "new" not in bound:
        return None
    return bound["old"], bound["new"], bound.get("count")


def json_separators(e: ir.Filter) -> tuple[str, str] | None:
    """tojson's separators (item, key) if given as a list (a tuple) of two
    string constants, else None."""
    x = e.kwargs.get("separators")
    if not isinstance(x, ir.List) or len(x.items) != 2:
        return None
    a, b = (i.value if isinstance(i, ir.Const) else None for i in x.items)
    return (a, b) if isinstance(a, str) and isinstance(b, str) else None


def indent_args(args: list[V], kwargs: dict[str, V]) -> tuple[str, bool, bool] | None:
    """Jinja's indent's indention, first, blank (do_indent(s, width=4,
    first=False, blank=False)) where its arguments are known constants: the
    width an int (a bool too: " " times it; at most LITERAL_MAX) or a
    string (without a surrogate; of at most LITERAL_MAX bytes), first and
    blank a scalar (their truth); not a Markup (Jinja's: the lines
    escaped); else None."""
    names = ("width", "first", "blank")
    if len(args) > len(names) or not set(kwargs) <= set(names[len(args):]):
        return None
    given = dict(zip(names, args)) | kwargs
    scalar = {"int", "bool", "str", "none", "float"}
    if any(x.err or not x.exact() or x.safe or not x.kinds <= scalar for x in given.values()):
        return None  # (undefined, a Markup: Jinja escapes the lines; not translated)
    width = given["width"].value if "width" in given else 4
    if isinstance(width, int) and width <= LITERAL_MAX:
        indention = " " * width
    elif isinstance(width, str) and not any(0xD800 <= ord(c) <= 0xDFFF for c in width) \
            and len(width.encode()) <= LITERAL_MAX:
        indention = width  # (UTF-8: no surrogate; one C literal)
    else:
        return None
    return (indention, bool(given["first"].value) if "first" in given else False,
            bool(given["blank"].value) if "blank" in given else False)


def json_options(e: ir.Filter) -> bool | None:
    """*e*'s ensure_ascii (tojson; transformers' default false) where its
    options are known and, but for it, keep Python's json.dumps of a scalar
    as without them: no positional ones, indent an int or none, sort_keys
    and ensure_ascii a bool, separators two string constants; else None."""
    ok = {"indent": lambda v: v is None or type(v) is int,
          "sort_keys": lambda v: type(v) is bool, "ensure_ascii": lambda v: type(v) is bool}
    if e.args or not all(k == "separators" and json_separators(e) is not None
                         or k in ok and isinstance(x, ir.Const) and ok[k](x.value)
                         for k, x in e.kwargs.items()):
        return None
    x = e.kwargs.get("ensure_ascii")
    return x.value if isinstance(x, ir.Const) and type(x.value) is bool else False


def string_method(e: ir.Method) -> str | None:
    """The kind of *e*'s value (bool, int, str, strs) if it is a str method the
    translation knows with arguments it knows: startswith / endswith of a
    constant string; count of a constant string (int: Python's count of
    non-overlapping occurrences); removeprefix / removesuffix of a
    constant string; find / rfind / index / rindex of a constant string
    (int: its index in code points); isspace / isalpha / isdecimal /
    isdigit / isnumeric / isalnum / isascii / islower / isupper / istitle
    (bool, see str_class); upper / lower / capitalize (as the filters),
    title, swapcase, casefold (Python's); strip / lstrip / rstrip of none
    or of constant ASCII characters (UTF-8: never a part of another character); split of a
    constant non-empty separator or of none, or none given (whitespace:
    str.isspace's runs; strs: its pieces, indexed, in a for, its length);
    replace of old, new and maybe a count, positional (see
    Analysis._expr_Method)."""
    if e.name == "replace":
        return "str" if not e.kwargs and len(e.args) in (2, 3) else None
    if e.name == "join":  # (positional: the iterable)
        return "str" if not e.kwargs and len(e.args) == 1 else None
    if e.name == "splitlines":
        return "strs" if splitlines_keep(e) is not None else None
    if e.name in _PAD_METHODS:  # (positional only: width, a constant fillchar)
        ok = not e.kwargs and 1 <= len(e.args) <= (1 if e.name == "zfill" else 2) and (
            len(e.args) == 1 or isinstance(e.args[1], ir.Const)
            and type(e.args[1].value) is str and len(e.args[1].value) == 1)
        return "str" if ok else None
    if e.name == "expandtabs":  # (positional only: tabsize)
        return "str" if not e.kwargs and len(e.args) <= 1 else None
    if e.name in ("partition", "rpartition"):  # (an empty separator: Python's ValueError)
        ok = not e.kwargs and len(e.args) == 1 and isinstance(e.args[0], ir.Const) \
            and type(e.args[0].value) is str and e.args[0].value != ""
        return "strs" if ok else None
    if e.name in ("split", "rsplit"):
        arg = e.args[0] if e.args else None
        ok = arg is None or isinstance(arg, ir.Const) and (
            arg.value is None or type(arg.value) is str and arg.value != "")
        return "strs" if ok and split_max(e) is not None else None
    if e.kwargs or len(e.args) > 1:
        return None
    arg = e.args[0] if e.args else None
    if e.name in ("startswith", "endswith", "count", "removeprefix", "removesuffix") \
            or e.name in _FIND_METHODS:
        ok = isinstance(arg, ir.Const) and type(arg.value) is str
        kind = {"removeprefix": "str", "removesuffix": "str", "startswith": "bool",
                "endswith": "bool"}.get(e.name, "int")
        return kind if ok else None
    if e.name in _CLASS_METHODS:
        return "bool" if arg is None else None
    if e.name in _CASE_METHODS:
        return "str" if arg is None else None
    if e.name in ("strip", "lstrip", "rstrip"):
        ok = arg is None or isinstance(arg, ir.Const) and (
            arg.value is None or type(arg.value) is str and arg.value.isascii())
        return "str" if ok else None
    return None


def splitlines_keep(e: ir.Method) -> bool | None:
    """Of ``splitlines([keepends])`` (positional or keyword): its keepends
    (a constant bool or int, by its truth; absent false), None if it is not
    one (or the arguments are others)."""
    given = e.args + [e.kwargs[k] for k in e.kwargs if k == "keepends"]
    if set(e.kwargs) - {"keepends"} or len(given) > 1:
        return None
    if not given:
        return False
    k = given[0]
    if not isinstance(k, ir.Const) or not isinstance(k.value, int):  # (a bool an int)
        return None
    return bool(k.value)


def split_max(e: ir.Method) -> int | None:
    """Of ``split(sep[, maxsplit])`` (``rsplit``) (positional or keyword): its maxsplit, a
    constant int (a bool as one; negative: every separator, -1), None if it
    is not one (or the arguments are others) or out of a 32-bit C long's
    range (the C's argument on every target)."""
    given = e.args[1:] + [e.kwargs[k] for k in e.kwargs if k == "maxsplit"]
    if len(e.args) > 2 or set(e.kwargs) - {"maxsplit"} or len(given) > 1:
        return None
    if not given:
        return -1
    m, sign = given[0], 1
    if isinstance(m, ir.Neg):  # (a negative one: lowered so, folded after the analysis)
        m, sign = m.operand, -1
    if not isinstance(m, ir.Const) or not isinstance(m.value, int):  # (a bool an int)
        return None
    value = sign * int(m.value)
    if not -2**31 <= value < 2**31:
        return None
    return max(value, -1)


# Jinja's tests that never fail (of a string, none, undefined and the
# constants), with their number of arguments (other counts: a TypeError).
_SAFE_TESTS = {"equalto": 1, "eq": 1, "==": 1, "ne": 1, "!=": 1,
               "defined": 0, "undefined": 0, "none": 0, "string": 0, "in": 1,
               "mapping": 0, "iterable": 0, "sequence": 0, "number": 0, "boolean": 0,
               "integer": 0, "float": 0, "true": 0, "false": 0}
_CONSTANT_TYPES = (str, int, bool, type(None))


def test_values(args: list[ir.Expr]) -> list | None:
    """The values of the constant arguments *args* of a selection (a list
    literal of constants a tuple of their values), else None."""
    values: list = []
    for x in args:
        if isinstance(x, ir.Const):
            values.append(x.value)
        elif isinstance(x, ir.List) and all(isinstance(y, ir.Const) for y in x.items):
            values.append(tuple(y.value for y in x.items if isinstance(y, ir.Const)))
        else:
            return None
    return values


def attr_test(e: ir.Filter) -> bool:
    """*e* (selectattr / rejectattr) of a constant attribute name, a test
    that never fails and constant arguments."""
    values = test_values(e.args)
    if e.kwargs or not values:
        return False
    name, *test = values
    return type(name) is str and _safe_test(test)


def item_test(e: ir.Filter) -> bool:
    """*e* (select / reject) of a test that never fails and constant
    arguments (none: its truth)."""
    values = test_values(e.args)
    if e.name not in ("select", "reject") or e.kwargs or values is None:
        return False
    return _safe_test(values)


def _safe_test(test: list) -> bool:
    """Whether *test* (a test's name and its arguments; none: the truth
    value) never fails, its arguments constants of str, int, bool, none
    (of in a tuple of them: Python's in of a list)."""
    if not test:
        return True  # its truth value
    if test[0] == "in":
        return len(test) == 2 and type(test[1]) is tuple \
            and all(type(x) in _CONSTANT_TYPES for x in test[1])
    return _SAFE_TESTS.get(test[0]) == len(test) - 1 \
        and all(type(x) in _CONSTANT_TYPES for x in test[1:])


# The safe tests (_SAFE_TESTS) of undefined, of any constant argument
# (None: no test, its truth).
_OF_UNDEFINED: dict[str | None, bool] = {
    None: False, "equalto": False, "eq": False, "==": False, "ne": True, "!=": True,
    "defined": False, "undefined": True, "none": False, "string": False, "in": False,
    "mapping": False, "iterable": True, "sequence": True, "number": False, "boolean": False,
    "integer": False, "float": False, "true": False, "false": False}


def _of_chars(e: ir.Filter) -> bool | None:
    """Whether *e* (selectattr / rejectattr, see attr_test) of a string
    takes its characters: the attribute (not one of str's) undefined, the
    test of it Jinja's (equalto: false of every constant, its truth: false);
    None: not known so (an attribute of str, a path, an index)."""
    name, *test = test_values(e.args) or [None]
    # (Jinja's attribute path: split at ".", a part of digits an index, the
    # character's own)
    if not isinstance(name, str) or "." in name or name.isdigit() or hasattr(str, name):
        return None
    taken = _OF_UNDEFINED.get(str(test[0]) if test else None)
    return None if taken is None else taken != (e.name == "rejectattr")


def absent(x: ir.Expr | None) -> bool:
    """A slice's bound (step) *x* is absent: none, or the constant none."""
    return x is None or isinstance(x, ir.Const) and x.value is None


def _chars(kinds: frozenset[str]) -> bool:
    """A for over a value of *kinds*: over a string's characters."""
    return "str" in kinds and kinds <= {"str", "none", "undefined"}


# The values of kind jv in the C (struct <p>_v: see jsonrt): of the tools,
# lists and dicts built at render time.
_DYNAMIC = frozenset({"json", "slist", "list"})


def map_filter(e: ir.Filter) -> str | None:
    """The filter name of ``x | map(name)`` of a filter of a string (see
    _STR_FILTERS) or ``length`` / ``count`` the translation maps (its C per
    item jsonrt.MAP_FILTERS), else None."""
    if e.name == "map" and len(e.args) == 1 and not e.kwargs \
            and isinstance(e.args[0], ir.Const) and isinstance(e.args[0].value, str) \
            and (e.args[0].value in _STR_FILTERS or e.args[0].value in ("length", "count")) \
            and e.args[0].value in jsonrt.MAP_FILTERS:
        return e.args[0].value
    return None


def unique_case(e: ir.Filter) -> bool | None:
    """Of ``x | unique(case_sensitive=c)`` (c a constant: its truth;
    positional too; no attribute) whether case sensitive, else None."""
    if e.name != "unique" or len(e.args) > 1 or set(e.kwargs) - {"case_sensitive"} \
            or e.args and e.kwargs:
        return None
    c = e.args[0] if e.args else e.kwargs.get("case_sensitive", ir.Const(False))
    if not isinstance(c, ir.Const) or type(c.value) not in (str, int, bool, type(None)):
        return None
    return bool(c.value)


def batch_args(e: ir.Filter) -> tuple[int, ir.Expr | None] | None:
    """Of ``x | batch(n, fill)`` (``slice`` alike; n a constant int from 1
    to 65536, the items of a list at most: of batch, its rows at most; of
    slice n lists, see P_jcols; fill, also as fill_with, absent or the
    constant none: None) n and fill, else None."""
    if e.name not in ("batch", "slice") or not 1 <= len(e.args) <= 2 \
            or set(e.kwargs) - {"fill_with"} or len(e.args) == 2 and e.kwargs:
        return None
    n = e.args[0]
    if not isinstance(n, ir.Const) or type(n.value) is not int or not 1 <= n.value <= 65536:
        return None
    fill = e.args[1] if len(e.args) == 2 else e.kwargs.get("fill_with")
    return n.value, None if absent(fill) else fill


def xmlattr_args(e: ir.Filter) -> bool | None:
    """Of ``x | xmlattr(autospace)`` (autospace, also as a keyword, absent
    or a constant) its truth value (absent: true), else None."""
    if e.name != "xmlattr" or len(e.args) + len(e.kwargs) > 1 or set(e.kwargs) - {"autospace"}:
        return None
    arg = e.args[0] if e.args else e.kwargs.get("autospace")
    if arg is None:
        return True
    if not isinstance(arg, ir.Const) or isinstance(arg.value, (list, tuple, dict)):
        return None
    return bool(arg.value)


# The tests of a selection of an argument known only at the render
# (runtime_test): Python's ==, !=, in, its ordering >, >=, <, <= (see
# P_jcmpv: of a pair it cannot order the render fails; codes of P_jselattr).
RUNTIME_TESTS = {"equalto": 8, "eq": 8, "==": 8, "ne": 9, "!=": 9, "in": 10,
                 "gt": 20, ">": 20, "greaterthan": 20, "ge": 21, ">=": 21,
                 "lt": 22, "<": 22, "lessthan": 22, "le": 23, "<=": 23}


def runtime_test(e: ir.Filter) -> tuple[str, ir.Expr] | None:
    """Of ``x | selectattr(name, test, arg)`` (rejectattr alike; select,
    reject without the name; name a constant string) of a test of
    RUNTIME_TESTS and one argument (of an order test any), not one of
    constants (see attr_test, item_test: a string, an int, a bool, none;
    of in a list of them), the test's name and the argument, else None."""
    k = 0 if e.name in ("select", "reject") else 1
    if e.name not in ("select", "reject", "selectattr", "rejectattr") or e.kwargs \
            or len(e.args) != k + 2:
        return None
    name, test, arg = (e.args[0] if k else None), e.args[k], e.args[k + 1]
    if k and not (isinstance(name, ir.Const) and type(name.value) is str):
        return None
    if not isinstance(test, ir.Const) or not isinstance(test.value, str) \
            or test.value not in RUNTIME_TESTS or (attr_test(e) if k else item_test(e)):
        return None
    return test.value, arg


# The tests of a remainder of a selection of a value (see P_jselattr:
# their codes): Python's item % 2 == 1, % 2 == 0, % n == 0 (n a constant
# int, a bool; of 0 Jinja's error) of an int, a bool (see P_jint: a
# float, an int beyond 32 bits not translated, the render fails); of a
# string its % format (see P_jstrmod: false, or Python's error); of
# another item Python's error.
MOD_TESTS = {"odd": 24, "even": 25, "divisibleby": 26}


def mod_test(e: ir.Filter) -> tuple[str, int] | None:
    """Of ``x | selectattr(name, test[, n])`` (rejectattr alike; select,
    reject without the name; name a constant string) of a test of
    MOD_TESTS (n: of divisibleby, a constant int within 32 bits, else
    none) the test's name and its divisor (odd, even: 2), else None."""
    k = 0 if e.name in ("select", "reject") else 1
    values = test_values(e.args)
    if e.name not in ("select", "reject", "selectattr", "rejectattr") or e.kwargs \
            or values is None or len(values) < k + 1:
        return None
    if k and type(values[0]) is not str:
        return None
    test, *args = values[k:]
    if test not in MOD_TESTS:
        return None
    if test != "divisibleby":
        return (test, 2) if not args else None
    if len(args) != 1 or type(args[0]) not in (int, bool) or not -2**31 < args[0] < 2**31:
        return None
    return test, int(args[0])


def select_attribute(e: ir.Filter) -> list[str | int] | None:
    """The attribute path's parts of ``x | selectattr(name, test, arg)``
    (rejectattr alike; see attr_test, runtime_test, attribute_parts); of
    ``x | select(test, arg)`` (reject alike, see item_test) none (the item
    itself); else None."""
    if item_test(e) or e.name in ("select", "reject") \
            and (runtime_test(e) is not None or mod_test(e) is not None):
        return []
    if e.name not in ("selectattr", "rejectattr") \
            or not attr_test(e) and runtime_test(e) is None and mod_test(e) is None:
        return None
    name = e.args[0]
    assert isinstance(name, ir.Const) and isinstance(name.value, str)  # (see attr_test)
    return attribute_parts(name.value)


def map_attribute(e: ir.Filter) -> tuple[list[str | int], ir.Expr | None] | None:
    """Of ``x | map(attribute='a.b', default=d)`` (a constant attribute
    path, as Jinja's make_attrgetter: its parts, of ASCII digits an int; d
    a constant, none: no default) its parts and default, else None."""
    if e.name != "map" or e.args or not e.kwargs or set(e.kwargs) - {"attribute", "default"}:
        return None
    attr, default = e.kwargs.get("attribute"), e.kwargs.get("default")
    if not isinstance(attr, ir.Const) or type(attr.value) is not str:
        return None
    if default is not None and not (isinstance(default, ir.Const)
                                    and type(default.value) in (str, int, bool, type(None))):
        return None
    parts = attribute_parts(attr.value)
    if parts is None:
        return None
    if default is not None and isinstance(default, ir.Const) and default.value is None:
        default = None
    return parts, default


def attribute_parts(path: str) -> list[str | int] | None:
    """The parts of a constant attribute path (Jinja's
    _prepare_attribute_parts: split at dots, of ASCII digits an int), None
    where not translated."""
    parts: list[str | int] = []
    for part in path.split("."):
        if part.isdigit() and not (part.isascii() and len(part) <= 4300
                                   and len(part.lstrip("0")) <= 10 and int(part) <= 2**31 - 1):
            # (Python's int of other digits, beyond 32 bits; of more digits
            # than Python's int reads: Jinja's ValueError)
            return None
        if "\0" in part:
            return None
        parts.append(int(part) if part.isdigit() else part)
    return parts


def sort_options(e: ir.Filter) -> tuple[bool, bool, list[str | int]] | None:
    """Of ``x | sort(reverse, case_sensitive, attribute)`` (constants,
    positional or keywords; reverse, case_sensitive their truth; attribute
    a path without a comma, an int, none) its reverse, case_sensitive and
    attribute parts (none: no parts, the item itself), else None."""
    names = ("reverse", "case_sensitive", "attribute")
    if e.name != "sort" or len(e.args) > len(names) or set(e.kwargs) - set(names) \
            or set(e.kwargs) & set(names[:len(e.args)]):
        return None
    options = dict(zip(names, e.args, strict=False)) | e.kwargs
    values = {}
    for name in names:
        c = options.get(name, ir.Const(None if name == "attribute" else False))
        if not isinstance(c, ir.Const) or type(c.value) not in (str, int, bool, type(None)):
            return None
        values[name] = c.value
    parts = _attribute_option(values["attribute"])
    if parts is None:
        return None
    return bool(values["reverse"]), bool(values["case_sensitive"]), parts


def groupby_args(e: ir.Filter) -> tuple[list[str | int], bool] | None:
    """Of ``x | groupby(attribute, default, case_sensitive)`` (constants,
    positional or keywords; attribute a path without a comma, an int;
    default none; case_sensitive its truth) the attribute's parts and
    case_sensitive, else None."""
    names = ("attribute", "default", "case_sensitive")
    if e.name != "groupby" or not 1 <= len(e.args) + len(e.kwargs) \
            or len(e.args) > len(names) or set(e.kwargs) - set(names) \
            or set(e.kwargs) & set(names[:len(e.args)]):
        return None
    options = dict(zip(names, e.args, strict=False)) | e.kwargs
    values = {}
    for name in names:
        c = options.get(name, ir.Const(None if name != "case_sensitive" else False))
        if not isinstance(c, ir.Const) or type(c.value) not in (str, int, bool, type(None)):
            return None
        values[name] = c.value
    if "attribute" not in options or values["attribute"] is None \
            or values["default"] is not None:
        return None
    parts = _attribute_option(values["attribute"])
    if parts is None:
        return None
    return parts, bool(values["case_sensitive"])


def _attribute_option(attr: object) -> list[str | int] | None:
    """The parts of a filter's constant attribute (a path without a comma,
    an int, none: no parts, the item itself), else None."""
    if attr is None:
        return []
    if type(attr) is int and 0 <= attr <= 2**31 - 1:
        return [attr]
    if isinstance(attr, str) and "," not in attr:
        return attribute_parts(attr)
    return None


def minmax_options(e: ir.Filter) -> tuple[bool, list[str | int]] | None:
    """Of ``x | min(case_sensitive, attribute)`` (max; constants, positional
    or keywords; case_sensitive its truth; attribute see _attribute_option)
    its case_sensitive and attribute parts, else None."""
    names = ("case_sensitive", "attribute")
    if e.name not in ("min", "max") or len(e.args) > len(names) \
            or set(e.kwargs) - set(names) or set(e.kwargs) & set(names[:len(e.args)]):
        return None
    options = dict(zip(names, e.args, strict=False)) | e.kwargs
    cs = options.get("case_sensitive", ir.Const(False))
    attr = options.get("attribute", ir.Const(None))
    if not isinstance(cs, ir.Const) or type(cs.value) not in (str, int, bool, type(None)) \
            or not isinstance(attr, ir.Const):
        return None
    parts = _attribute_option(attr.value)
    if parts is None:
        return None
    return bool(cs.value), parts


def sum_options(e: ir.Filter) -> tuple[list[str | int], ir.Expr | None] | None:
    """Of ``x | sum(attribute, start)`` (positional or keywords; attribute
    a constant, see _attribute_option) its attribute parts and start (None:
    left out, 0), else None."""
    names = ("attribute", "start")
    if e.name != "sum" or len(e.args) > len(names) or set(e.kwargs) - set(names) \
            or set(e.kwargs) & set(names[:len(e.args)]):
        return None
    options = dict(zip(names, e.args, strict=False)) | e.kwargs
    attr = options.get("attribute", ir.Const(None))
    if not isinstance(attr, ir.Const):
        return None
    parts = _attribute_option(attr.value)
    if parts is None:
        return None
    return parts, options.get("start")


_INT_MAX = 2**31 - 1  # (ints of the translation: within ±_INT_MAX, see P_jint)


def _sum(e: ir.Filter, a: V, items: list[V] | None, args: list[V],
         kwargs: dict[str, V]) -> V:
    """Jinja's sum (do_sum: Python's sum of the items, of their attribute,
    from start): of a list literal of known items folded (its error
    Python's); start an int: of a list literal, a list built at the render,
    a value of the tools, a string an int (see P_jsum: of ints, bools; within ours); of a call sum
    does not take Python's error; else not translated."""
    names = ("attribute", "start")
    if len(args) > len(names) or not set(kwargs) <= set(names) \
            or any(n in kwargs for n in names[:len(args)]):
        return FAILS  # (Python's TypeError of the call)
    options = sum_options(e)
    if options is None:
        return TOP
    parts, start = options
    st = kwargs["start"] if "start" in kwargs else args[1] if len(args) > 1 else const(0)
    if items is not None and not parts and st.exact() and not st.err \
            and st.kinds <= {"int", "bool", "float"} \
            and all(v.exact() and not v.err and v.kinds != {"undefined"} for v in items):
        values: list[Any] = [v.value for v in items]
        first: Any = st.value
        try:  # (folded: Python's sum, of floats as it adds them)
            value = sum(values, first)
        except TypeError:  # (Python's error: not added)
            return FAILS
        if isinstance(value, float) and not math.isfinite(value) \
                or type(value) is int and abs(value) > _INT_MAX:
            return TOP
        return const(value)
    if st.kinds != {"int"}:
        return TOP
    if items is None and not (a.kinds and a.kinds <= {"json", "str", "none", "undefined", "list",
                                                         "slist"}):
        return TOP  # (a list built at the render too, see emit)
    if a.md and parts:  # (of messages as values their fields read: not translated)
        return TOP
    if items is not None and not parts and all(v.kinds in ({"int"}, {"bool"}) for v in items):
        lo = st.lo + sum(v.lo if v.kinds == {"int"} else 0 for v in items)
        hi = st.hi + sum(v.hi if v.kinds == {"int"} else 1 for v in items)
        if -_INT_MAX <= lo and hi <= _INT_MAX:
            return interval(lo, hi, st.err or any(v.err for v in items))
    return interval(-_INT_MAX, _INT_MAX, True)


def _jsonish(v: V) -> bool:
    """*v* a value of the tools, a list or dict (or none, undefined)."""
    return bool(v.kinds & _DYNAMIC) and v.kinds <= _DYNAMIC | {"none", "undefined"}


GENERATORS = frozenset({"map", "select", "reject", "selectattr", "rejectattr", "unique",
                        "batch", "slice"})


# The tests of a generator translated: Jinja's of a generator object (it
# defined, iterable; not undefined, none, a string, a number, a mapping, a sequence,
# callable, true, false).
GENERATOR_TESTS = {"defined": True, "iterable": True, **dict.fromkeys(
    ("undefined", "none", "string", "number", "integer", "float", "boolean", "mapping",
     "sequence", "callable", "true", "false"), False)}


def generator(e: ir.Expr) -> bool:
    """*e* a filter Jinja's is a generator of (whatever its operand and
    arguments: not iterated before its use), not a list; its ``length``
    (Python's len) and ``last`` (Python's reversed) Jinja's error."""
    return isinstance(e, ir.Filter) and e.name in GENERATORS


def reversible_str(kinds: frozenset[str], tools: bool = False) -> bool:
    """x | reverse outside a for's iterable translated of a value of
    *kinds*: a string (maybe none, undefined; see Getitem.of_filter); with
    *tools* (its str taken: "reverse_jstr") a value of the tools too (see
    P_jrev)."""
    ok = {"str", "none", "undefined"} | ({"json"} if tools else set())
    return bool(kinds) and kinds <= ok and kinds != {"undefined"}


def reversible(kinds: frozenset[str]) -> bool:
    """A for over ``x | reverse`` of *kinds* translated: as over x[::-1] (of
    the messages, a list, a split's pieces: the same items); of a value of
    the tools, a string (maybe undefined, none) as over Python's list of it
    reversed (an object's keys, a string's characters; see P_jlist)."""
    return kinds in ({"msgs"}, {"strs"}) or bool(kinds) and kinds <= _REVERSIBLE


# (see reversible: as Python's list of it reversed)
_REVERSIBLE = _DYNAMIC | {"str", "undefined", "none"}


def first_last(kinds: frozenset[str]) -> bool:
    """``| first`` / ``| last`` of *kinds* translated: as item 0 / -1 of the
    messages, of a split's pieces (not maybe undefined, none: their item's
    semantics, not the filter's); of a string, none, undefined see
    P_fchar; of a value of the tools, a list, a dict (or none, undefined)
    see P_jfl."""
    return kinds in ({"msgs"}, {"strs"}) or kinds <= {"str", "none", "undefined"} \
        or kinds <= _DYNAMIC | {"none", "undefined"}


def stringish(v: V) -> bool:
    """*v* a string or none (or undefined), not surely undefined."""
    return bool(v.kinds & {"str", "none"}) and v.kinds <= {"str", "none", "undefined"}


def no_attribute(key: str) -> bool:
    """A string and none lack the attribute *key* (Python's: its methods,
    its dunders are the template's; the sandbox's unsafe ones aside)."""
    return not key.startswith("_") and not hasattr(str, key) and not hasattr(None, key)


def _py(v: V) -> object:
    """The Python value of an exact *v* (undefined: a value of its own,
    equal only to itself, as Jinja's Undefined)."""
    return _UNDEF if v.kinds == {"undefined"} else v.value


_UNDEF = object()


def _with_macros(stmts: list[ir.Stmt]) -> list[ir.Stmt]:
    """Every statement of *stmts* (see ir.walk) and of the bodies of the
    macros their expressions call (expanded inline, functions: once)."""
    seen: set[ir.Macro] = set()
    out: list[ir.Stmt] = []

    def walk(body: list[ir.Stmt]) -> None:
        for s in ir.walk(body):
            out.append(s)
            for f in fields(s):  # its expressions (nested statements: walked)
                calls(getattr(s, f.name))

    def calls(x: object) -> None:
        if isinstance(x, (list, tuple)):
            for y in x:
                calls(y)
        elif isinstance(x, dict):  # (kwargs)
            for y in x.values():
                calls(y)
        elif isinstance(x, ir.Expr):
            if isinstance(x, ir.MacroCall):
                walk(x.body)
            elif isinstance(x, ir.FnCall) and x.macro not in seen:
                seen.add(x.macro)
                walk(x.macro.body)
            for f in fields(x):
                if f.name != "body":  # (a MacroCall's: walked)
                    calls(getattr(x, f.name))

    walk(stmts)
    return out


def mixed_names(stmts: list[ir.Stmt], values: Values) -> frozenset[str]:
    """The variables of *stmts* (of the macros they call too) set to a
    message (the messages) and to a list, a dict, a value of the tools (by
    their reached values): the message there a value (a dict, a list of
    them; see _escape)."""
    kinds: dict[str, frozenset[str]] = {}
    for s in _with_macros(stmts):
        if isinstance(s, ir.Set) and not isinstance(s.expr, ir.Namespace) and s.expr in values:
            kinds[s.sym.name] = kinds.get(s.sym.name, frozenset()) | values[s.expr].kinds
    return frozenset(n for n, k in kinds.items()
                     if k & {"msg", "msgs"} and k & _DYNAMIC and k != TOP.kinds)


def _analysis(stmts: list[ir.Stmt], fields: tuple[str, ...] | None) -> Analysis:
    """The analysis of *stmts*, its mixed_names (as values) a fixpoint."""
    names: frozenset[str] = frozenset()
    for _ in range(len(_with_macros(stmts)) + 2):  # (each round one name more)
        analysis = Analysis(fields, names)
        analysis.run(stmts)
        mixed = mixed_names(stmts, analysis.values)
        if mixed <= names:  # (one no longer mixed: as a value already)
            return analysis
        names = names | mixed
    raise TemplateUnsupported("variables of the messages and values: no fixpoint")


def message_fields(stmts: list[ir.Stmt]) -> tuple[str, ...]:
    """The fields of a message the C API sets for the template *stmts*:
    those chat_add sets, then the fields it reads of a message (sorted;
    those of JSON_FIELDS JSON values, the others strings); of a message as
    a value (a dict) also the keys it reads of a value (a constant)."""
    analysis = _analysis(stmts, None)
    read = analysis.fields_read
    if analysis.msg_values:
        read = read | {k for k in analysis.value_keys if "\0" not in k and not hasattr(dict, k)}
    return FIELDS + tuple(sorted(read - set(FIELDS)))


def analyze(stmts: list[ir.Stmt], fields: tuple[str, ...]) -> tuple[Values, frozenset[str]]:
    """The value of every reached expression of *stmts* (*fields*: of a
    message, those the C API sets), the variables set to a message as a
    value (see mixed_names)."""
    analysis = _analysis(stmts, fields)
    return analysis.values, analysis.as_values


def _interval_compare(op: str, a: V, b: V) -> bool | None:
    """``a <op> b`` of two ints if their intervals decide it."""
    if op in ("eq", "ne") and (a.hi < b.lo or b.hi < a.lo):
        return op == "ne"
    lt = True if a.hi < b.lo else False if a.lo >= b.hi else None
    le = True if a.hi <= b.lo else False if a.lo > b.hi else None
    gt = None if le is None else not le
    ge = None if lt is None else not lt
    return {"lt": lt, "lteq": le, "gt": gt, "gteq": ge}.get(op)


def _comparable(op: str, a: V, b: V) -> bool:
    """``a <op> b`` cannot fail (Python: == and != never; an order of ints,
    bools (an int 0 / 1) or of strings; in of a string in a string, of
    anything in messages)."""
    if op in ("eq", "ne"):
        return True
    if op in ("lt", "lteq", "gt", "gteq"):
        return a.kinds == b.kinds == {"str"} \
            or bool(a.kinds) and bool(b.kinds) and a.kinds | b.kinds <= {"int", "bool"} \
            or bool(a.kinds) and bool(b.kinds) and "float" in a.kinds | b.kinds \
            and a.kinds | b.kinds <= {"int", "bool", "float"}
    if op in ("in", "notin"):  # (of a dict: a key hashable; of undefined: no items)
        return b.kinds == {"msgs"} or a.kinds == b.kinds == {"str"} \
            or b.kinds == {"undefined"} \
            or b.kinds <= {"msg", "undefined"} and a.kinds <= {"str", "int", "bool", "none",
                                                               "undefined"}
    return False


def markup_filter(e: ir.Expr) -> bool:
    """*e* a Markup (a filter of _MARKUP's) whatever its operand."""
    return isinstance(e, ir.Filter) and e.name in _MARKUP and not e.args and not e.kwargs

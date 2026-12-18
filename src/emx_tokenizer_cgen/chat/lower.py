"""jinja2's syntax tree of a chat template to the IR (:mod:`.ir`).

Resolves names under Jinja's scoping.  A ``for`` body is a scope: the
names it sets are its own symbols (also where the body reads them before
its set: each iteration starts with the enclosing value, as Jinja's code
generator copies it); its target and ``loop`` are the loop's.  ``if`` is
no scope.  A name no scope sets is a global: the ones transformers passes
(``messages``, ``add_generation_prompt``, ``raise_exception``, the special
tokens of the config, ``tools``: the caller's, see :class:`~.ir.Tools`,
or none; ``documents``: none, the C API has none), else undefined if the
template sets it somewhere (a read before its set, outside the body that
sets it), else unknown.

A macro (defined at the top level, also in an if there) is expanded inline
at each call after its definition where it is surely defined (the call in
the branch defining it; one defined in exclusive branches each, the one of
the call's branch): a :class:`~.ir.MacroCall`, its body lowered per call in a
scope of its own (its parameters and the names it sets; else the
globals).  It reads no template variable (its value would be the one at
the call); ``caller()`` only of a call block's (its body expanded there,
see Lowering._caller_call).  One calling itself (directly or through
other macros) is a function instead: an :class:`~.ir.FnCall` of its
:class:`~.ir.Macro`, its body lowered once (a default of a parameter a
constant).

The lowering never refuses a template: a construct it does not know
becomes an :class:`~.ir.Unsupported` node, refused only where it is
translated.
"""

from __future__ import annotations

import copy
import math
import re
import string
from collections.abc import Callable
from typing import cast

from jinja2 import nodes
from jinja2.compiler import find_undeclared
from jinja2.defaults import DEFAULT_POLICIES

from . import ir

# tokenizer_config.json keys transformers passes as template variables
# (special_tokens_map).
SPECIAL_VARS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token",
                "mask_token")
# The variables transformers always passes: none without tools or
# documents (the C API has no documents).
PASSED_VARS = ("tools", "documents")
# The globals of transformers' Jinja environment (functions and Jinja's own)
# and self (the template reference): defined, not translated.  Every other
# name not set in the template is undefined (transformers passes no more
# variables).
ENV_GLOBALS = ("cycler", "dict", "joiner", "lipsum", "namespace", "range", "self",
               "strftime_now")

_BINOPS: dict[type[nodes.Node], str] = {
    nodes.Add: "add", nodes.Sub: "sub", nodes.Mul: "mul", nodes.Div: "div",
    nodes.FloorDiv: "floordiv", nodes.Mod: "mod", nodes.Pow: "pow"}


_Branch = tuple[tuple[int, int], ...]  # per if (outermost first): its node's id, the branch


def _exclusive(a: _Branch, b: _Branch) -> bool:
    """Whether code in branches *a* and code in *b* never both run: in
    different branches of one if."""
    for x, y in zip(a, b):
        if x != y:
            return x[0] == y[0]
    return False


def _sets(body: list[nodes.Node]) -> list[str]:
    """The names a scope's statements set (not those of a nested for body),
    in program order."""
    names: list[str] = []
    stack = list(reversed(body))
    while stack:
        node = stack.pop()
        if isinstance(node, (nodes.For, nodes.Macro, nodes.With, nodes.FilterBlock)):
            # (a scope of its own)
            continue
        if isinstance(node, nodes.CallBlock):  # (its body: a macro's, see _caller_call)
            stack.append(node.call)
            continue
        if isinstance(node, nodes.AssignBlock):  # (its body: a scope of its own)
            if isinstance(node.target, nodes.Name) and node.target.name not in names:
                names.append(node.target.name)
            continue
        if isinstance(node, nodes.Assign) and isinstance(node.target, nodes.Name):
            if node.target.name not in names:
                names.append(node.target.name)
        stack += reversed(list(node.iter_child_nodes()))
    return names


def _reads_body_names(filt: nodes.Filter, body: list[nodes.Node]) -> bool:
    """A filter of a block reads a name its body binds (a set, a macro
    defined in it: Jinja's frame of the block, the filter read after it)."""
    bound = set(_sets(body)) | {m.name for b in body for m in
                                ([b] if isinstance(b, nodes.Macro) else b.find_all(nodes.Macro))}
    return bool({n.name for n in filt.find_all(nodes.Name)} & bound)


# Filters that only iterate their operand (Jinja: iter of it, its items in
# order): of ``x | reverse`` the same as of x[::-1] iterated; not length,
# last (Python's reversed of an iterator), tojson, string (its repr).
_ITERATING = frozenset({"list", "join", "first", "map", "select", "reject", "selectattr",
                        "rejectattr", "sort", "unique", "min", "max", "sum", "batch",
                        "slice"})
# Filters whose result is the same of a tuple as of a list of its items
# (its repr not taken): a tuple literal their operand lowered as a list.
_SEQ_FILTERS = _ITERATING | {"length", "count", "last", "tojson", "reverse"}


def _reads_item(body: list[nodes.Node]) -> bool:
    """*body* (a for's) reads the for's ``loop.previtem`` / ``nextitem``
    (not of an inner for: its iterable, test, else only)."""
    for node in body:
        if isinstance(node, nodes.Getattr) and isinstance(node.node, nodes.Name) \
                and node.node.name == "loop" and node.attr in ("previtem", "nextitem"):
            return True
        if isinstance(node, nodes.For):
            if _reads_item([node.iter, *([node.test] if node.test else []), *node.else_]):
                return True
            continue
        if _reads_item(list(node.iter_child_nodes())):
            return True
    return False


def _negative_base(node: nodes.Pow) -> int | float | None:
    """Of ``a ** b`` not constant (Jinja's: then compiled) with a constant
    a (folded by Jinja) a negative number: -a, else None."""
    try:
        node.as_const()
        return None
    except nodes.Impossible:
        pass
    try:
        a = node.left.as_const()
    except nodes.Impossible:
        return None
    if isinstance(a, (int, float)) and not isinstance(a, bool) and a < 0:
        return -a
    return None


_AFFIX_METHODS = ("startswith", "endswith")
# Filters of a string always a string (Jinja's: of the output of a filter
# block, see _stmt_FilterBlock)
_STR_FILTERS = frozenset({"upper", "lower", "trim", "replace", "center", "indent", "title",
                          "capitalize", "string", "escape", "e", "forceescape", "safe",
                          "reverse", "join", "urlencode"})
# Jinja's special names of a macro (its parameters where read before a set)
_SPECIAL = ("caller", "kwargs", "varargs")


def _in_argument(node: nodes.Filter) -> int | None:
    """The position of the argument of the test in of select / reject,
    selectattr / rejectattr *node* (a tuple: as the list of its items, see
    _Lowerer._seq), else None."""
    if node.name not in ("select", "reject", "selectattr", "rejectattr"):
        return None
    k = 0 if node.name in ("select", "reject") else 1
    test = node.args[k] if len(node.args) > k else None
    if isinstance(test, nodes.Const) and test.value == "in" and len(node.args) == k + 2:
        return k + 1
    return None


class _Scope:
    def __init__(self, syms: dict[str, ir.Sym], loop: ir.For | None = None,
                 target: str | None = None, targets: tuple[str, ...] = (),
                 loopvar: bool = True):
        self.syms = syms
        self.loop = loop
        self.loopvar = loopvar  # loop its for's (not in its test: the outer one)
        self.target = target
        self.targets = targets  # of a tuple target (names): the item's elements
        self.macros: set[str] = set()  # the macros defined in it so far
        # of the template's (top) scope, per name both a macro and a
        # variable: what it is bound to so far, in the order written (Jinja's
        # one name): "macro", "set", "maybe" (a set in an if after the macro)
        self.bound: dict[str, str] = {}

    def own(self, name: str) -> ir.Expr | None:
        """*name* in this scope: its symbol, the for's target or loop."""
        if name in self.syms:
            return ir.Name(self.syms[name])
        if name == self.target:
            assert self.loop is not None  # (a target: of a for)
            return ir.Item(self.loop)
        if name in self.targets:  # (the last of a name twice: Python's unpacking)
            assert self.loop is not None
            k = len(self.targets) - 1 - self.targets[::-1].index(name)
            return ir.Getitem(ir.Item(self.loop), ir.Const(k))
        if self.loop is not None and name == "loop" and self.loopvar:
            return ir.LoopVar(self.loop)
        return None


# Jinja's tests of a remainder (test_even, test_odd, test_divisibleby):
# value % 2 == 0, % 2 == 1, % num == 0 (num: its argument).
_MOD_TESTS: dict[str, int | str] = {"even": 0, "odd": 1, "divisibleby": "num"}
# Jinja's tests of a comparison (operator.eq, ..., test_in): its operator.
_COMPARE_TESTS = {"eq": "eq", "equalto": "eq", "==": "eq", "ne": "ne", "!=": "ne",
                  "lt": "lt", "lessthan": "lt", "<": "lt", "le": "lteq", "<=": "lteq",
                  "gt": "gt", "greaterthan": "gt", ">": "gt", "ge": "gteq", ">=": "gteq",
                  "in": "in"}


def _invariant(node: nodes.Expr, target: str) -> bool:
    """*node* the same value wherever read in the test of a for of target
    *target* as outside it, never failing: a constant, a name other than
    the target (a set of the body local to it), a list, a tuple of such."""
    if isinstance(node, (nodes.List, nodes.Tuple)):
        return all(_invariant(item, target) for item in node.items)
    return isinstance(node, nodes.Const) \
        or isinstance(node, nodes.Name) and node.name != target


def _select_test(node: nodes.For, hoist: Callable[[nodes.Expr], nodes.Expr] | None = None
                 ) -> tuple[nodes.Expr, nodes.Expr] | None:
    """Of ``for x in s | selectattr(attr, test, args...) if t`` (a name x;
    rejectattr: not; args positional, attr a constant path as Jinja's
    make_attrgetter: getitem per part, of ASCII digits an int): the
    operand s and the test of x it is the same as (Jinja's select runs
    first: ``<test of x[attr]> and t``), else None.  Jinja evaluates args
    once, at the call: one not _invariant *hoist* (evaluated before the
    for: of none, of an operand that may call, None)."""
    f = node.iter
    if not isinstance(f, nodes.Filter) or f.name not in ("selectattr", "rejectattr") \
            or f.node is None or not f.args or f.kwargs or f.dyn_args or f.dyn_kwargs \
            or not isinstance(node.target, nodes.Name) or node.recursive:
        return None
    attr, *rest = f.args
    if not isinstance(attr, nodes.Const) or type(attr.value) is not str:
        return None
    item: nodes.Expr = nodes.Name(node.target.name, "load")
    for part in attr.value.split("."):
        if part.isdigit() and not (part.isascii() and len(part) <= 4300):
            return None  # (Python's int of other digits; Jinja's ValueError)
        key = int(part) if part.isdigit() else part
        item = nodes.Getitem(item, nodes.Const(key), "load")
    if rest:
        name = rest[0]
        if not isinstance(name, nodes.Const) or type(name.value) is not str:
            return None
        args = list(rest[1:])
        if name.value == "in":  # (of a tuple its items: Python's in, as of a list)
            args = [nodes.List(a.items) if isinstance(a, nodes.Tuple) else a for a in args]
        target = node.target.name
        if not all(_invariant(a, target) for a in args):
            if hoist is None or any(True for _ in f.node.find_all(nodes.Call)):
                return None
            args = [a if _invariant(a, target) else hoist(a) for a in args]
        test: nodes.Expr = nodes.Test(item, name.value, args, [], None, None)
    else:
        test = item  # (its truth)
    if f.name == "rejectattr":
        test = nodes.Not(test)
    if node.test is not None:
        test = nodes.And(test, node.test)
    return f.node, test


def _surrogate(s: str) -> bool:
    """Whether *s* has a lone surrogate (Python's, not UTF-8: an output of
    it a value, the C translation refuses it where reached, see
    translate)."""
    return any(0xD800 <= ord(c) <= 0xDFFF for c in s)


class Lowering:
    def __init__(self, config: dict | None, tools: bool = True):
        """*tools*: ``tools`` the caller's (:class:`~.ir.Tools`), else none."""
        self.temps = 0  # the temporaries made (see ir.Let)
        self.globals: dict[str, ir.Expr] = {
            "messages": ir.Messages(), "add_generation_prompt": ir.AddGenerationPrompt(),
            "raise_exception": ir.RaiseException(),
            "strftime_now": ir.Function("strftime_now"), "range": ir.Function("range")}
        for var in PASSED_VARS:
            self.globals[var] = ir.Const(None)
        if tools:
            self.globals["tools"] = ir.Tools()
        # From the config only: transformers' special_tokens_map is the
        # config's as well for the models of the report (it checks the
        # prompts); a token only tokenizer.json names is undefined here.
        for var in SPECIAL_VARS:
            value = (config or {}).get(var)
            if isinstance(value, dict):
                value = value.get("content")
            if isinstance(value, str):
                self.globals[var] = ir.Const(value)
        self.scopes: list[_Scope] = []
        # defined so far: per name its definitions with the if branches they
        # are in (a str: refused, why)
        self.macros: dict[str, list[tuple[_Branch, nodes.Macro]] | str] = {}
        self.expanding: list[str] = []  # the macros being expanded (innermost last)
        # per macro being expanded (as expanding): the call block it is the
        # call of and the lowering's state there (see _caller_call), else None
        self.callers: list[tuple[nodes.CallBlock, tuple] | None] = []
        # per macro being expanded (as expanding): Jinja's special names
        # its body reads before a set (its parameters caller, kwargs,
        # varargs; the others its variables)
        self.specials: list[set[str]] = []
        # per macro being lowered (innermost last): the template's top-level
        # scope its names resolve to (Jinja's: at the call), None for a
        # function's (one body for all calls: not translated)
        self.tops: list[_Scope | None] = []
        self.functions: dict[str, ir.Macro] = {}  # the macros calling themselves
        # Jinja's groupby: the filters translated (a for's iterable, see
        # _stmt_For) and the fors whose target is a group (Python's tuple:
        # only its grouper, list, items 0, 1 read; see _group)
        self.group_iters: set[int] = set()
        self.group_loops: set[int] = set()
        self.template_names: set[str] = set()  # the names the template sets
        self.macro_names: set[str] = set()  # the macros the template defines (anywhere)
        # the variables a set binds to a tuple literal (see _stmt_Assign),
        # the variables read as a value (not as of _seq: its items)
        self.tuple_syms: set[ir.Sym] = set()
        self.value_reads: list[ir.Sym] = []
        self.copies: dict[ir.Sym, ir.Sym] = {}  # a variable set first to another's value
        # loop.changed (see _changed): the statements its calls in the
        # statement being lowered add before it (None: not in a statement),
        # whether in a part not always evaluated, the macro calls made in
        # it; per for its last arguments; per call its value (in the
        # statement: lowered again the one call; a macro's body, a caller's
        # lowered per call, each a statement of its own)
        self.hoisted: list[ir.Stmt] | None = None
        self.lazy = 0
        self.calls = 0
        self.changed_last: dict[int, ir.Sym] = {}
        self.changed_of: dict[int, ir.Expr] = {}
        self.branch: _Branch = ()  # the if branches lowered in (outermost first)
        # per macro definition in an if (its node's id): the symbol true once
        # it ran (Jinja's name bound; see _guarded_call)
        self.defined: dict[int, ir.Sym] = {}

    def lower(self, template: nodes.Template) -> list[ir.Stmt]:
        self.scopes = []
        top = _Scope({})
        top.syms = {name: self._local(name, top) for name in _sets(template.body)}
        self.template_names = set(top.syms)
        self.macro_names = {m.name for m in template.find_all(nodes.Macro)}
        self.tuple_syms, self.value_reads, self.copies = set(), [], {}
        self.scopes = [top]
        stmts = self.block(template.body)
        for sym in self.value_reads:
            # (a variable before its first set: its outer one's value)
            s: ir.Sym | None = sym
            while s is not None and s not in self.tuple_syms:
                s = s.outer if s.outer is not None else self.copies.get(s)
            if s is not None:  # (anywhere: also in an if branch never taken)
                raise ir.TemplateUnsupported(f"a variable set to a tuple ({sym.name}) as a value")
        return stmts

    # --- names ---------------------------------------------------------

    def _sym(self, name: str) -> ir.Sym | None:
        """The symbol *name* resolves to, if a scope sets it."""
        e = self.name(name)
        return e.sym if isinstance(e, ir.Name) else None

    def name(self, name: str) -> ir.Expr:
        # A macro's name after its definition in the scope: Jinja's Macro
        # object (defined, true, its repr as text); before it, and after the
        # block of a local one, undefined.
        as_value = ir.Unsupported(f"macro {name} as a value")
        for scope in reversed(self.scopes):
            e = scope.own(name)
            if e is not None:
                if name in scope.macros and scope.bound.get(name) != "set":
                    return as_value  # (the macro maybe bound: see _bind)
                return e
            if name in scope.macros:
                return as_value
        if self.expanding and self.tops[-1] is None and name in self.macro_names:
            # (a macro calling itself: one body for all calls, before and
            # after the definition)
            return as_value
        if self.expanding and self.tops[-1] is not None and name in self.tops[-1].macros \
                and self.tops[-1].bound.get(name) != "set":
            return as_value
        if self.expanding and name in self.specials[-1]:
            # (the macro's own, Jinja's special parameters: not the
            # template's variable of the name)
            return ir.Unsupported(f"macro {self.expanding[-1]} reading {name}")
        if self.expanding and name in self.template_names:
            top = self.tops[-1]
            if top is None:
                return ir.Unsupported(f"macro {self.expanding[-1]} reading variable {name}")
            e = top.own(name)
            assert e is not None  # (a name the template sets: a symbol of the top)
            return e
        if name in self.globals:  # a node per use
            return copy.copy(self.globals[name])
        if name in ENV_GLOBALS:
            return ir.Unsupported(f"variable {name}")
        return ir.Undefined()

    def _target(self, name: str) -> ir.Sym:
        """The symbol a ``set`` of *name* sets: of the innermost scope
        setting it (a macro of the name maybe bound there: see _bind)."""
        for scope in reversed(self.scopes):
            e = scope.own(name)
            if isinstance(e, ir.Name):
                return e.sym
        raise AssertionError(name)  # (a scope sets it: its _sets)

    def _bind(self, name: str, kind: str) -> None:
        """*name* bound in the template's scope (not in a for's, a macro's,
        a set block's) to its macro (*kind* "macro") or set ("set"; in an
        if after the macro "maybe", either after it): see _Scope.bound."""
        if len(self.scopes) != 1 or self.expanding:
            return
        top = self.scopes[0]
        if kind == "set" and self.branch and top.bound.get(name) in ("macro", "maybe"):
            kind = "maybe"
        top.bound[name] = kind

    def _macro_bound(self, name: str) -> str | None:
        """Of a call of macro *name* (defined so far) here: None where it is
        the macro (no variable of the name, or the template's bound to the
        macro so far), else why not translated (a variable maybe, Jinja's
        call of it)."""
        for scope in reversed(self.scopes):
            if scope.own(name) is not None:
                if name in scope.macros and scope.bound.get(name) == "macro":
                    return None
                if name in scope.macros and scope.bound.get(name) == "maybe":
                    return f"macro {name} maybe set to a variable"
                return "expression Call"
        if self.expanding and name in self.template_names:
            top = self.tops[-1]
            if top is None:  # (a function: one body for all calls)
                return f"macro {self.expanding[-1]} reading variable {name}"
            if top.bound.get(name) == "maybe":
                return f"macro {name} maybe set to a variable"
            if top.bound.get(name) == "set":
                return "expression Call"
        return None

    def _local(self, name: str, scope: _Scope) -> ir.Sym:
        """A symbol of *scope* (being entered): starting with what *name*
        means there."""
        e = scope.own(name) if name in (scope.target, "loop", *scope.targets) else None
        if e is None:
            e = self.name(name)
        if isinstance(e, ir.Name):
            return ir.Sym(name, outer=e.sym)
        return ir.Sym(name, initial=e)

    # --- statements ----------------------------------------------------

    def block(self, body: list[nodes.Node]) -> list[ir.Stmt]:
        out: list[ir.Stmt] = []
        for node in body:
            out += self.stmt(node)
        return out

    def stmt(self, node: nodes.Node) -> list[ir.Stmt]:
        method = getattr(self, f"_stmt_{type(node).__name__}", None)
        if method is None:
            return [ir.UnsupportedStmt(f"statement {type(node).__name__}")]
        saved = self.hoisted, self.lazy, self.calls, self.changed_of
        self.hoisted, self.lazy, self.calls, self.changed_of = [], 0, 0, {}
        out = method(node)
        hoisted, calls = self.hoisted, self.calls
        self.hoisted, self.lazy, self.calls, self.changed_of = saved
        if hoisted and calls:  # (its arguments evaluated before the macro's effects)
            return [ir.UnsupportedStmt("loop.changed in a statement calling a macro")]
        return hoisted + out

    def _stmt_Scope(self, node: nodes.Scope) -> list[ir.Stmt]:
        return self.block(node.body)

    def _stmt_Output(self, node: nodes.Output) -> list[ir.Stmt]:
        out: list[ir.Stmt] = []
        for child in node.nodes:
            if isinstance(child, nodes.TemplateData):  # (as a constant: see below)
                child = nodes.Const(child.data, lineno=child.lineno)
            if isinstance(child, nodes.Const) and isinstance(child.value, str) \
                    and not _surrogate(child.value):
                out.append(ir.Text(child.value.encode("utf-8")))
            elif isinstance(child, nodes.Call) and isinstance(child.node, nodes.Name) \
                    and self._maybe_defined(child.node.name):
                out.append(self._guarded_call(child.node.name, child))
            elif isinstance(child, nodes.Call) and isinstance(child.node, nodes.Name) \
                    and child.node.name not in self.macros and not self._caller_here(child):
                # The function first: raise_exception, or what is unknown.
                callee = self.name(child.node.name)
                if isinstance(callee, ir.RaiseException):
                    out.append(ir.Raise())
                else:
                    out.append(ir.Out(callee if isinstance(callee, ir.Unsupported)
                                      and child.node.name != "dict" else self.expr(child)))
            else:
                out.append(ir.Out(self._stringified(child)))
        return out

    def _stringified(self, node: nodes.Expr) -> ir.Expr:
        """*node* where Jinja takes its str (output, ``~``): of ``x |
        reverse`` a value of the tools too (see ir.Getitem, P_jrev)."""
        e = self.expr(node)
        if isinstance(e, ir.Getitem) and e.of_filter == "reverse_str" \
                and isinstance(node, nodes.Filter) and node.name == "reverse":
            e.of_filter = "reverse_jstr"
        return e

    def _stmt_Assign(self, node: nodes.Assign) -> list[ir.Stmt]:
        if isinstance(node.target, nodes.NSRef):
            return [ir.SetAttr(self._sym(node.target.name), node.target.name,
                               node.target.attr, self.expr(node.node))]
        if not isinstance(node.target, nodes.Name):
            return [ir.UnsupportedStmt(f"set of {type(node.target).__name__}")]
        sym = self._target(node.target.name)
        # (before the name is bound: Jinja's order; a tuple as a list of its
        # items: the variable read only for them, see lower)
        if isinstance(node.node, nodes.Tuple):
            value = self._seq(node.node)
            self.tuple_syms.add(sym)
        else:
            value = self.expr(node.node)
        self._bind(node.target.name, "set")
        return [ir.Set(sym, value)]

    def _stmt_AssignBlock(self, node: nodes.AssignBlock) -> list[ir.Stmt]:
        """``{% set x %}...{% endset %}``: x the body's output (a string), as
        a macro without parameters called in place: its body in a scope of
        its own (Jinja's inner frame: its sets end with it) seeing this
        one.  ``{% set x | f(...) %}``: x the filters of it (of any kind)."""
        if not isinstance(node.target, nodes.Name):
            return [ir.UnsupportedStmt(f"set block of {type(node.target).__name__}")]
        if node.filter is not None and _reads_body_names(node.filter, node.body):
            # (Jinja's: the arguments in the body's scope, after it)
            return [ir.UnsupportedStmt("set block of a filter argument reading a name it sets")]
        scope = _Scope({})
        self.scopes.append(scope)
        scope.syms = {name: self._local(name, scope) for name in _sets(node.body)}
        body = self.block(node.body)
        self.scopes.pop()
        if ir.leaves_loop(body):  # (a value: no way out of the loop from it)
            return [ir.UnsupportedStmt("set block leaving its loop")]
        call = ir.MacroCall(f"set block {node.target.name}", [], [], body)
        if node.filter is None:
            sym = self._target(node.target.name)
            self._bind(node.target.name, "set")
            return [ir.Set(sym, call)]
        out = ir.Sym("filter block", initial=ir.Undefined())  # (see _filtered)
        value = self._filtered(node.filter, out, self.expr)
        sym = self._target(node.target.name)
        self._bind(node.target.name, "set")
        return [ir.Set(out, call), ir.Set(sym, value)]

    def _filtered(self, filt: nodes.Filter, sym: ir.Sym, lower):
        """*lower* of the filters *filt* (Jinja's of a block: the innermost
        one's operand None) of *sym*'s value: read by a name no template has
        (in a scope of its own: of nested blocks the innermost)."""
        inner = filt
        while isinstance(inner.node, nodes.Filter):
            inner = inner.node
        self.scopes.append(_Scope({sym.name: sym}))
        saved, inner.node = inner.node, nodes.Name(sym.name, "load", lineno=filt.lineno)
        try:
            return lower(filt)
        finally:
            inner.node = saved
            self.scopes.pop()

    def _stmt_FilterBlock(self, node: nodes.FilterBlock) -> list[ir.Stmt]:
        """``{% filter f(...) | g %}body{% endfilter %}``: an output of the
        filters of the body's output (Jinja's), the body as a set block's (a
        macro without parameters called there, its sets its own)."""
        scope = _Scope({})
        self.scopes.append(scope)
        scope.syms = {name: self._local(name, scope) for name in _sets(node.body)}
        body = self.block(node.body)
        self.scopes.pop()
        if ir.leaves_loop(body):  # (Jinja's: the body's output dropped)
            return [ir.UnsupportedStmt("filter block leaving its loop")]
        if _reads_body_names(node.filter, node.body):
            # (Jinja's: the arguments in the body's scope, after it; its
            # sets end with the body here)
            return [ir.UnsupportedStmt("filter block of an argument reading a name it sets")]
        if node.filter.name not in _STR_FILTERS:
            # (Jinja's: written as is, the render's join of other than a
            # string fails)
            return [ir.UnsupportedStmt(f"filter block of filter {node.filter.name}")]
        # (the body's output set first, as of a set block, read by the
        # innermost filter as its operand)
        name = "filter block"
        sym = ir.Sym(name, initial=ir.Undefined())
        out = self._filtered(node.filter, sym,
                             lambda f: self._stmt_Output(nodes.Output([f], lineno=f.lineno)))
        return [ir.Set(sym, ir.MacroCall(name, [], [], body)), *out]

    def _stmt_With(self, node: nodes.With) -> list[ir.Stmt]:
        """``{% with a = x, ... %}body{% endwith %}``: the values evaluated in
        order in this scope (Jinja's: ``b = a`` the outer a), the body in a
        scope of its own (its sets end with it) seeing this one; as a macro
        of the targets as parameters called in place."""
        names = [t.name for t in node.targets if isinstance(t, nodes.Name)]
        if len(names) < len(node.targets):
            return [ir.UnsupportedStmt("with of a target other than a name")]
        if len(set(names)) < len(names):
            return [ir.UnsupportedStmt("with of a target twice")]
        if "loop" in names:  # (Jinja's: in a for, its loop lost after it)
            return [ir.UnsupportedStmt("with of a target loop")]
        args = [self.expr(v) for v in node.values]
        scope = _Scope({})
        params = [ir.Sym(n, initial=a) for n, a in zip(names, args)]
        scope.syms = dict(zip(names, params))
        self.scopes.append(scope)
        for n in _sets(node.body):
            if n not in scope.syms:
                scope.syms[n] = self._local(n, scope)
        body = self.block(node.body)
        self.scopes.pop()
        if ir.leaves_loop(body):  # (a value: no way out of the loop from it)
            return [ir.UnsupportedStmt("with leaving its loop")]
        lead = next((i for i, a in enumerate(args) if not isinstance(a, ir.Const)), len(args))
        return [ir.Out(ir.MacroCall("with", params, args, body, lead))]

    def _stmt_If(self, node: nodes.If) -> list[ir.Stmt]:
        outer = self.branch
        branches = []
        for i, (test, body) in enumerate([(node.test, node.body),
                                          *((e.test, e.body) for e in node.elif_)]):
            cond = self.expr(test) if i == 0 else self._lazy(test)
            self.branch = (*outer, (id(node), i))
            branches.append((cond, self.block(body)))
            self.branch = outer
        self.branch = (*outer, (id(node), len(branches)))
        orelse = self.block(node.else_)
        self.branch = outer
        return [ir.If(branches, orelse)]

    def _stmt_CallBlock(self, node: nodes.CallBlock) -> list[ir.Stmt]:
        """``{% call f(...) %}body{% endcall %}``: the output of the call of
        macro f (as one of an output), its ``caller(...)`` the body as a
        macro of the block's parameters called there, seeing the scope here
        (Jinja's closure, see _caller_call).  Of a macro not reading
        ``caller`` Jinja's error (its unexpected argument)."""
        call = node.call
        name = call.node.name if isinstance(call.node, nodes.Name) else None
        if name is None or name not in self.macros:
            return [ir.UnsupportedStmt("call block of other than a macro")]
        defs = self.macros[name]
        why = defs if isinstance(defs, str) else self._macro_bound(name)
        if why is not None:
            return [ir.UnsupportedStmt(why if why != "expression Call"
                                       else f"call block of variable {name}")]
        macro = self._macro(name)
        if isinstance(macro, str):  # (maybe not defined here)
            return [ir.UnsupportedStmt(f"call block of macro {name} maybe not defined")]
        if name in self.functions or self._recursive(name):
            return [ir.UnsupportedStmt(f"call block of macro {name} calling itself")]
        special = _SPECIAL
        if any(a.name in special for a in [*macro.args, *node.args]):
            return [ir.UnsupportedStmt("call block of a parameter caller, kwargs or varargs")]
        if find_undeclared(node.body, special):  # (the body's own: a macro's)
            return [ir.UnsupportedStmt("call block reading caller, kwargs or varargs")]
        reads = find_undeclared(macro.body, special)  # (Jinja's: read before a set)
        if reads & {"kwargs", "varargs"}:  # (caller then one of the kwargs)
            return [ir.UnsupportedStmt(f"call block of macro {name} reading kwargs or varargs")]
        if "caller" not in reads:  # (Jinja's error: an unexpected argument)
            return [ir.Raise()]
        site = (list(self.scopes), list(self.expanding), list(self.tops), list(self.callers),
                list(self.specials), self.branch)
        return [ir.Out(self._macro_call(name, call, caller=(node, site)))]

    def _caller_here(self, node: nodes.Call) -> bool:
        """*node* is ``caller(...)`` of the macro being expanded (no
        variable of the name)."""
        return isinstance(node.node, nodes.Name) and node.node.name == "caller" \
            and bool(self.expanding) and all(scope.own("caller") is None for scope in self.scopes)

    def _caller_call(self, node: nodes.Call) -> ir.Expr:
        """``caller(...)`` in a macro called by a call block: its body as a
        macro's (its parameters, defaults and the names it sets its own)
        lowered in the block's scope and state (a ``caller`` in it not
        translated: Jinja's own)."""
        entry = self.callers[-1] if self.callers else None
        if entry is None:  # (Jinja's: undefined, called: its error)
            return ir.Unsupported(f"macro {self.expanding[-1]} reading caller")
        block, (scopes, expanding, tops, callers, specials, branch) = entry
        names = [a.name for a in block.args]
        if node.dyn_args is not None or node.dyn_kwargs is not None or len(node.args) > len(names) \
                or any(k.key not in names[len(node.args):] for k in node.kwargs):
            return ir.Unsupported("caller called with other arguments than its parameters")
        given = dict(zip(names, (self.expr(a) for a in node.args)))
        given.update((k.key, self.expr(k.value)) for k in node.kwargs)
        saved = (self.scopes, self.expanding, self.tops, self.callers, self.specials, self.branch)
        scope = _Scope({})
        self.scopes = [*scopes, scope]
        self.expanding, self.tops, self.branch = list(expanding), list(tops), branch
        self.specials = list(specials)
        self.callers = [*callers[:-1], None] if callers else []
        try:
            defaults = dict(zip(names[len(names) - len(block.defaults):], block.defaults))
            params = []
            for n in names:  # a default: evaluated in the body (the parameters before it)
                arg = given[n] if n in given else self.expr(defaults[n]) if n in defaults \
                    else ir.Undefined()
                params.append(ir.Sym(n, initial=arg))
                scope.syms[n] = params[-1]
            for n in _sets(block.body):
                if n not in scope.syms:
                    scope.syms[n] = self._local(n, scope)
            args = [*given.values(), *(p.initial for p in params if p.name not in given
                                       and p.initial is not None
                                       and not isinstance(p.initial, ir.Undefined))]
            body = self.block(block.body)
        finally:
            self.scopes, self.expanding, self.tops, self.callers, self.specials, self.branch = saved
        if ir.leaves_loop(body):  # (a macro's: no way out of the loop from it)
            return ir.Unsupported("call block leaving its loop")
        lead = next((i for i, a in enumerate(args) if not isinstance(a, ir.Const)), len(args))
        return ir.MacroCall("call block", params, args, body, lead)

    def _stmt_Macro(self, node: nodes.Macro) -> list[ir.Stmt]:
        """A definition: no output; its calls after it are expanded (one in
        a for or a macro, of a name also set or global, defined again where
        the other may be defined: refused)."""
        name = node.name
        defs = self.macros.get(name, [])
        self.scopes[-1].macros.add(name)
        if len(self.scopes) > 1 or self.expanding:
            self.macros[name] = f"macro {name} not defined at the top level"
        elif isinstance(defs, str):
            pass
        elif any(not _exclusive(b, self.branch) for b, _ in defs):
            self.macros[name] = f"macro {name} defined twice"
        elif name in self.template_names and self.branch or name in self.globals \
                or name in ENV_GLOBALS:
            # (one of a name the template sets: unconditional, see _bind)
            self.macros[name] = f"macro {name} of a name also set or global"
        else:
            self.macros[name] = [*defs, (self.branch, node)]
            if name in self.template_names:
                self._bind(name, "macro")
            if self.branch:  # (in an if: maybe not run)
                flag = self.defined[id(node)] = ir.Sym(f"macro {name}", initial=ir.Const(False))
                return [ir.Set(flag, ir.Const(True))]
        return []

    def _macro(self, name: str) -> nodes.Macro | str:
        """Macro *name* (defined so far) as called here: the definition in
        the branches of the call (else maybe not defined; a str: refused,
        why)."""
        defs = self.macros[name]
        if isinstance(defs, str):
            return defs
        node = next((m for b, m in defs if self.branch[:len(b)] == b), None)
        return f"macro {name} maybe not defined" if node is None else node

    def _stmt_For(self, node: nodes.For) -> list[ir.Stmt]:
        iter_, test = node.iter, node.test
        # (a selection's test arguments: evaluated once, before the for, see
        # _select_test)
        pre: list[ir.Stmt] = []
        args: dict[str, ir.Sym] = {}

        def hoist(arg: nodes.Expr) -> nodes.Expr:
            self.temps += 1
            sym = ir.Sym(f"%selarg{self.temps}", initial=ir.Undefined())
            pre.append(ir.Set(sym, self.expr(arg)))
            args[sym.name] = sym
            return nodes.Name(sym.name, "load")
        select = _select_test(node, hoist)
        if select is not None:  # (a for over a selection: a for ... if over its operand)
            iter_, test = select
        target = node.target.name if isinstance(node.target, nodes.Name) else None
        items = node.target.items if isinstance(node.target, nodes.Tuple) else []
        names = [t.name for t in items if isinstance(t, nodes.Name)]
        targets = tuple(names) if len(names) == len(items) else ()
        seq = self._rows if targets else self._seq
        group = select is None and isinstance(iter_, nodes.Filter) \
            and iter_.name == "groupby" and not node.recursive \
            and (target is not None or len(targets) == len(items) == 2) \
            and not _reads_item(node.body) \
            and not (target is not None and any(
                n.name == target and n.ctx in ("store", "param")
                for b in node.body for n in b.find_all(nodes.Name)))
        if group:  # (Jinja's groups: iterated only, see _group)
            self.group_iters.add(id(iter_))
        if select is None and isinstance(iter_, nodes.Filter) and iter_.name == "reverse" \
                and not iter_.args and not iter_.kwargs and iter_.node is not None \
                and iter_.dyn_args is None and iter_.dyn_kwargs is None:
            # Jinja's reverse iterated: its items last to first, as x[::-1]
            # of a sequence (see analyze, Getitem.of_filter)
            it = ir.Getitem(seq(iter_.node), ir.Slice(None, None, ir.Const(-1)), "reverse")
        else:
            it = seq(iter_)
            if isinstance(it, ir.Range):  # (its items' bounds: see analyze)
                it.of_for = True
        loop = ir.For(iter=it,
                      filtered=node.recursive,
                      tuple_target=not isinstance(node.target, nodes.Name),
                      selected=select is not None)
        loop.unpack = len(targets)
        if group and target is not None:
            self.group_loops.add(id(loop))
        if test is not None:  # of the target, else outside (its loop the outer one)
            self.scopes.append(_Scope(args, loop, target, targets, loopvar=False))
            loop.test = self._lazy(test)
            self.scopes.pop()
        scope = _Scope({}, loop, target, targets)
        scope.syms = {name: self._local(name, scope) for name in _sets(node.body)}
        loop.locals = list(scope.syms.values())
        self.scopes.append(scope)
        loop.body = self.block(node.body)
        self.scopes.pop()
        last = self.changed_last.get(id(loop))
        if last is not None:  # (a new LoopContext each run of the for)
            pre.append(ir.Set(last, ir.Const(None)))
        if not node.else_:
            return [*pre, loop]
        # Jinja's else: where no iteration reached the end of the body (its
        # iteration indicator, a break, a continue skip it), in a scope of
        # its own (an inner frame: its sets local, starting with what the
        # name means outside)
        self.temps += 1
        flag = ir.Sym(f"%else{self.temps}", initial=ir.Const(True))
        loop.body.append(ir.Set(flag, ir.Const(False)))
        names = _sets(node.else_)
        inits: list[ir.Stmt] = []
        syms: dict[str, ir.Sym] = {}
        for name in names:
            e = self.name(name)
            if isinstance(e, ir.Unsupported):  # (refused where read before its set)
                syms[name] = ir.Sym(name, initial=e)
            else:
                syms[name] = ir.Sym(name, initial=ir.Undefined())
                inits.append(ir.Set(syms[name], e))
                if isinstance(e, ir.Name):  # (see lower: a variable set to a tuple)
                    self.copies[syms[name]] = e.sym
        self.scopes.append(_Scope(syms))
        orelse = self.block(node.else_)
        self.scopes.pop()
        return [*pre, ir.Set(flag, ir.Const(True)), loop,
                ir.If([(ir.Name(flag), inits + orelse)], [])]

    def _stmt_Break(self, node: nodes.Break) -> list[ir.Stmt]:
        return [ir.Break()]

    def _stmt_Continue(self, node: nodes.Continue) -> list[ir.Stmt]:
        return [ir.Continue()]

    # --- expressions ---------------------------------------------------

    def expr(self, node: nodes.Node) -> ir.Expr:
        if isinstance(node, nodes.Pow) and (neg := _negative_base(node)) is not None:
            # Jinja writes a constant base as Python source, a negative one
            # without parentheses: "-2 ** x" is Python's -(2 ** x).
            return ir.Neg(ir.BinOp("pow", self.expr(nodes.Const(neg)), self.expr(node.right)))
        if isinstance(node, nodes.Mod) and isinstance(node.left, nodes.Const) \
                and type(node.left.value) is str \
                and (e := self._percent(node.left.value, node.right)) is not None:
            return e
        if isinstance(node, nodes.BinExpr) and type(node) in _BINOPS:
            return ir.BinOp(_BINOPS[type(node)], self.expr(node.left), self.expr(node.right))
        method = getattr(self, f"_expr_{type(node).__name__}", None)
        e = method(node) if method else ir.Unsupported(f"expression {type(node).__name__}")
        if isinstance(e, ir.Unsupported) and not e.jinja:
            e.jinja = type(node).__name__
        return e

    def _percent(self, fmt: str, right: nodes.Expr) -> ir.Expr | None:
        """``fmt % right`` of a format of ``%s`` and ``%%`` only: Python's,
        its text with each argument's str (as ``~``), *right* a tuple of
        them (evaluated first, in order) or one (of one ``%s``); of a wrong
        count Python's TypeError (a sure one: [args] - 0). Else None (the
        operator)."""
        pieces = re.split(r"%(.)", fmt, flags=re.DOTALL)  # (text, spec, text, ...)
        specs = pieces[1::2]
        if any(c not in "s%" for c in specs) or "%" in pieces[-1]:
            return None
        n = specs.count("s")
        if isinstance(right, nodes.Tuple):
            args = [self.expr(x) for x in right.items]
        elif n == 0:
            return None  # (of a mapping its text, else Python's TypeError)
        else:
            args = [self.expr(right)]
        if len(args) != n:  # (the arguments evaluated, then the error)
            return ir.BinOp("sub", ir.List(args), ir.Const(0))
        parts: list[ir.Expr] = []
        text = pieces[0]
        it = iter(args)
        for c, after in zip(specs, pieces[2::2]):
            if c == "%":
                text += "%" + after
                continue
            if text:
                parts.append(ir.Const(text))
            parts.append(ir.Filter("string", next(it), of_concat=True))
            text = after
        if text or not parts:
            parts.append(ir.Const(text))
        e = parts[0]
        for p in parts[1:]:
            e = ir.BinOp("add", e, p)
        return e

    def _format(self, fmt: str, pos: list[ir.Expr], kw: dict[str, ir.Expr]) -> ir.Expr | None:
        """``fmt.format(pos..., kw...)`` of fields ``{}``, ``{0}``, ``{name}``
        only (``{{``, ``}}`` text): Python's, its text with each field's
        argument's str (as ``~``); the arguments evaluated first, in order
        (each once: a temporary unless a constant, a variable or a for's
        item); of a field without its argument, a bad format Python's error
        (a sure one: [args] - 0). Else None (the method)."""
        args = [*pos, *kw.values()]
        try:
            fields = list(string.Formatter().parse(fmt))
        except ValueError:
            return ir.BinOp("sub", ir.List(args), ir.Const(0))
        if any(f is not None and (spec or conv) for _, f, spec, conv in fields):
            return None
        lets: list[tuple[ir.Sym, ir.Expr]] = []

        def once(e: ir.Expr) -> ir.Expr:
            if isinstance(e, (ir.Const, ir.Name, ir.Item)):  # (read again: no effect)
                return e
            self.temps += 1
            sym = ir.Sym(f"%format{self.temps}", initial=ir.Undefined())
            lets.append((sym, e))
            return ir.Name(sym)
        values = [once(a) for a in args]
        named = dict(zip(kw, values[len(pos):]))
        parts: list[ir.Expr] = []
        auto: int | None = None  # (the next {} its index; None: none yet)
        manual = False
        for text, f, _, _ in fields:
            if text:
                parts.append(ir.Const(text))
            if f is None:
                continue
            if "." in f or "[" in f:
                return None  # (an attribute, an item of an argument)
            if f == "":
                auto = 0 if auto is None else auto
                f, auto = str(auto), auto + 1
            else:
                manual = manual or f.isdecimal()
            # (of decimal digits an index, Unicode's too; else a keyword's name)
            index = f.isdecimal()
            if auto is not None and manual or index and int(f) >= len(pos) \
                    or not index and f not in named:
                return ir.BinOp("sub", ir.List(args), ir.Const(0))
            v = values[int(f)] if index else named[f]
            parts.append(ir.Filter("string", v, of_concat=True))
        e: ir.Expr = parts[0] if parts else ir.Const("")
        for p in parts[1:]:
            e = ir.BinOp("add", e, p)
        for sym, value in reversed(lets):
            e = ir.Let(sym, value, e)
        return e

    def _expr_Const(self, node: nodes.Const) -> ir.Expr:
        if node.value is None or isinstance(node.value, (str, int, bool)) \
                or isinstance(node.value, float) and math.isfinite(node.value):
            return ir.Const(node.value)
        return ir.Unsupported(f"constant {type(node.value).__name__}")

    def _group(self, node: nodes.Node) -> ir.Expr | None:
        """Of *node* a name of a group of groupby (see _stmt_For) its item,
        else None."""
        if not isinstance(node, nodes.Name):
            return None
        e = self.name(node.name)
        return e if isinstance(e, ir.Item) and id(e.loop) in self.group_loops else None

    def _expr_Name(self, node: nodes.Name) -> ir.Expr:
        if self._group(node) is not None:  # (its repr, ==: a tuple's)
            return ir.Unsupported("a group of filter groupby as a value (Python's tuple)")
        e = self.name(node.name)
        if isinstance(e, ir.Name):  # (see lower: a variable set to a tuple)
            self.value_reads.append(e.sym)
        return e

    def _expr_List(self, node: nodes.List) -> ir.Expr:
        return ir.List([self.expr(x) for x in node.items])

    def _seq(self, node: nodes.Node) -> ir.Expr:
        """*node* where only its items are taken (iterated, a member, the
        operand of a filter of _SEQ_FILTERS, indexed): a tuple literal as a
        list of its items (Python's, in order); elsewhere a tuple is not
        translated (its repr, ==, not a list's); so is a range (ir.Range)."""
        if isinstance(node, nodes.Tuple):
            return ir.List([self.expr(x) for x in node.items])
        if isinstance(node, nodes.Call) and self._is_range(node):
            # (Python's range: its items those of the list of its ints)
            args = self._call_args(node)
            if args is None or args[1] or not 1 <= len(args[0]) <= 3:
                return ir.Unsupported("range of other arguments")
            return ir.Range(args[0])
        if isinstance(node, nodes.Name) and self._group(node) is not None:
            return ir.Unsupported("a group of filter groupby iterated")
        if isinstance(node, nodes.Name):  # (not a value read: see lower)
            e = self.name(node.name)
            if isinstance(e, ir.Unsupported) and not e.jinja:
                e.jinja = "Name"
            return e
        return self.expr(node)

    def _is_range(self, node: nodes.Call) -> bool:
        """*node* a call of Jinja's global ``range``."""
        return isinstance(node.node, nodes.Name) and node.node.name == "range" \
            and isinstance(self.name("range"), ir.Function)

    def _rows(self, node: nodes.Node) -> ir.Expr:
        """*node* iterated by a for unpacking its items (a tuple of names):
        of a list, a tuple literal its items as of :meth:`_seq` (a tuple
        unpacked as a list: only its items taken, loop.previtem, nextitem
        not translated); else :meth:`_seq`."""
        if isinstance(node, (nodes.List, nodes.Tuple)):
            return ir.List([self._seq(x) for x in node.items])
        return self._seq(node)

    def _expr_Dict(self, node: nodes.Dict) -> ir.Expr:
        items: list[tuple[str, ir.Expr]] = []
        for pair in node.items:
            key = pair.key
            if not isinstance(key, nodes.Const) or type(key.value) is not str:
                return ir.Unsupported("dict with a key not a string constant")
            if key.value in (k for k, _ in items):  # (Python's: the last value, first place)
                return ir.Unsupported(f"dict with key {key.value!r} twice")
            items.append((key.value, self.expr(pair.value)))
        return ir.Dict(items)

    def _expr_Getattr(self, node: nodes.Getattr) -> ir.Expr:
        group = self._group(node.node)
        if group is not None and node.attr in ("grouper", "list"):
            # (Jinja's _GroupTuple: its fields items 0, 1)
            return ir.Getitem(group, ir.Const(0 if node.attr == "grouper" else 1))
        return ir.Getattr(self.expr(node.node), node.attr)

    def _expr_Getitem(self, node: nodes.Getitem) -> ir.Expr:
        group = self._group(node.node)
        arg, sign = (node.arg.node, -1) if isinstance(node.arg, nodes.Neg) else (node.arg, 1)
        if group is not None and isinstance(arg, nodes.Const) and type(arg.value) is int \
                and -2 <= sign * arg.value <= 1:
            return ir.Getitem(group, ir.Const(sign * arg.value))
        items = node.node.items if isinstance(node.node, (nodes.List, nodes.Tuple)) else []
        if items and not isinstance(node.arg, nodes.Slice) \
                and all(isinstance(x, nodes.Const) and type(x.value) in (str, int, bool, type(None))
                        for x in items):
            # [c, ...][i] (constants): Python's index of an int (negative:
            # from the end) or a bool (0 / 1), out of range or another
            # index: undefined (Jinja's getitem); i evaluated once (a
            # temporary unless a constant or a variable).
            values = [cast(nodes.Const, x).value for x in items]  # (all, by the guard)
            n = len(values)
            arg = self.expr(node.arg)
            let = None
            if not isinstance(arg, (ir.Const, ir.Name)):
                self.temps += 1
                let = ir.Sym(f"%index{self.temps}", initial=ir.Undefined())
                value, arg = arg, ir.Name(let)

            def k() -> ir.Expr:
                return ir.Name(let) if let is not None else self.expr(node.arg)
            ints: ir.Expr = ir.Const(values[-1])
            for j in reversed(range(n - 1)):
                at = ir.Or(ir.Compare(k(), [("eq", ir.Const(j))]),
                           ir.Compare(k(), [("eq", ir.Const(j - n))]))
                ints = ir.CondExpr(at, ir.Const(values[j]), ints)
            in_range = ir.And(ir.Compare(k(), [("gteq", ir.Const(-n))]),
                              ir.Compare(k(), [("lt", ir.Const(n))]))
            ints = ir.CondExpr(in_range, ints, ir.Undefined())
            bools = ir.CondExpr(k(), ir.Const(values[1]) if n > 1 else ir.Undefined(),
                                ir.Const(values[0]))
            body = ir.CondExpr(ir.Test("integer", arg), ints,
                               ir.CondExpr(ir.Test("boolean", k()), bools, ir.Undefined()))
            return body if let is None else ir.Let(let, value, body)
        slice_ = isinstance(node.arg, nodes.Slice)  # (of a tuple a tuple: not translated)
        return ir.Getitem(self.expr(node.node) if slice_ else self._seq(node.node),
                          self.expr(node.arg))

    def _expr_Slice(self, node: nodes.Slice) -> ir.Expr:
        def opt(n):
            return None if n is None else self.expr(n)
        return ir.Slice(opt(node.start), opt(node.stop), opt(node.step))

    def _expr_Neg(self, node: nodes.Neg) -> ir.Expr:
        return ir.Neg(self.expr(node.node))

    def _expr_Not(self, node: nodes.Not) -> ir.Expr:
        return ir.Not(self.expr(node.node))

    def _expr_And(self, node: nodes.And) -> ir.Expr:
        left = self.expr(node.left)
        return ir.And(left, self._lazy(node.right))

    def _expr_Or(self, node: nodes.Or) -> ir.Expr:
        left = self.expr(node.left)
        return ir.Or(left, self._lazy(node.right))

    def _expr_CondExpr(self, node: nodes.CondExpr) -> ir.Expr:
        else_ = ir.Undefined() if node.expr2 is None else self._lazy(node.expr2)
        return ir.CondExpr(self.expr(node.test), self._lazy(node.expr1), else_)

    def _lazy(self, node: nodes.Node) -> ir.Expr:
        """*node* lowered where maybe not evaluated (see _changed)."""
        self.lazy += 1
        try:
            return self.expr(node)
        finally:
            self.lazy -= 1

    def _expr_Compare(self, node: nodes.Compare) -> ir.Expr:
        if len(node.ops) == 1 and node.ops[0].op in ("in", "notin") \
                and isinstance(node.ops[0].expr, (nodes.List, nodes.Tuple)) \
                and node.ops[0].expr.items \
                and all(isinstance(x, nodes.Const)
                        and type(x.value) in (str, int, float, bool, type(None))
                        for x in node.ops[0].expr.items):
            # x in [c, ...] (constants): x == c or ... (Python's list in: by
            # ==, a constant's identity no other value's); x lowered per item.
            # (Of no items: Jinja's False; x's evaluation kept: not this way.)
            eqs: list[ir.Expr] = [ir.Compare(self.expr(node.expr), [("eq", ir.Const(x.value))])
                                  for x in node.ops[0].expr.items if isinstance(x, nodes.Const)]
            chain = eqs[0]
            for eq in eqs[1:]:
                chain = ir.Or(chain, eq)
            return chain if node.ops[0].op == "in" else ir.Not(chain)
        return ir.Compare(self.expr(node.expr),
                          [(op.op, self._seq(op.expr) if op.op in ("in", "notin")
                            else self.expr(op.expr)) for op in node.ops])

    def _call_args(self, node, seq: int | None = None
                   ) -> tuple[list[ir.Expr], dict[str, ir.Expr]] | None:
        """The arguments of call / filter *node* (positional argument *seq*
        as of :meth:`_seq`)."""
        if node.dyn_args is not None or node.dyn_kwargs is not None:
            return None
        def kwarg(k: nodes.Keyword) -> ir.Expr:
            if isinstance(node, nodes.Filter) and node.name == "tojson" \
                    and k.key == "separators" and isinstance(k.value, nodes.Tuple):
                return ir.List([self.expr(x) for x in k.value.items])  # (json.dumps: as a list)
            return self.expr(k.value)
        return ([self._seq(a) if i == seq else self.expr(a) for i, a in enumerate(node.args)],
                {k.key: kwarg(k) for k in node.kwargs})

    def _expr_Test(self, node: nodes.Test) -> ir.Expr:
        op = _COMPARE_TESTS.get(node.name)
        if op is not None and len(node.args) == 1 and not node.kwargs \
                and node.dyn_args is None and node.dyn_kwargs is None:
            # (Jinja's operator.eq, ...; test_in: a comparison)
            return self.expr(nodes.Compare(node.node, [nodes.Operand(op, node.args[0])]))
        mod = _MOD_TESTS.get(node.name)
        args_ = [*node.args, *(k.value for k in node.kwargs if k.key == mod)]
        if mod is not None and len(args_) == (mod == "num") \
                and len(node.kwargs) == (len(args_) - len(node.args)) \
                and node.dyn_args is None and node.dyn_kwargs is None:
            # (Python's value % 2 == 0, ... of the num given by position or name)
            n, r = (args_[0], 0) if mod == "num" else (nodes.Const(2), mod)
            return self.expr(nodes.Compare(nodes.Mod(node.node, n),
                                           [nodes.Operand("eq", nodes.Const(r))]))
        if node.name in ("lower", "upper") and not node.args and not node.kwargs \
                and node.dyn_args is None and node.dyn_kwargs is None:
            # (Jinja's str(value).islower() / isupper())
            return ir.Method(f"is{node.name}", ir.Filter("string", self.expr(node.node)))
        if node.name == "sameas" and len(node.args) == 1 and not node.kwargs \
                and node.dyn_args is None and node.dyn_kwargs is None \
                and isinstance(node.args[0], nodes.Const) \
                and (node.args[0].value is None or type(node.args[0].value) is bool):
            # (Python's identity: of none, true, false Jinja's tests of them;
            # of another value not translated)
            name = {None: "none", True: "true", False: "false"}[node.args[0].value]
            return ir.Test(name, self.expr(node.node))
        args = self._call_args(node)
        if args is None:
            return ir.Unsupported(f"test {node.name} with arguments")
        return ir.Test(node.name, self.expr(node.node), *args)

    def _expr_Concat(self, node: nodes.Concat) -> ir.Expr:
        """``a ~ b ~ ...``: Jinja's ``"".join(str(x) ...)``, as
        ``(a | string) + (b | string) + ...`` (the fold drops a ``string``
        of a string)."""
        parts = [ir.Filter("string", self._stringified(n), of_concat=True) for n in node.nodes]
        e: ir.Expr = parts[0]
        for p in parts[1:]:
            e = ir.BinOp("add", e, p)
        return e

    def _expr_Filter(self, node: nodes.Filter) -> ir.Expr:
        if node.dyn_args is not None or node.dyn_kwargs is not None or node.node is None:
            return ir.Unsupported(f"filter {node.name}")
        if node.name in ("default", "d"):
            return self._default(node)
        if node.name == "groupby" and id(node) not in self.group_iters:
            return ir.Unsupported("filter groupby as a value (Python's tuples)")
        if node.name in ("first", "last") and not node.args and not node.kwargs:
            # Jinja's first / last item (undefined of none): of a sequence
            # its item 0 / -1 (see analyze, Getitem.of_filter)
            key = ir.Const(0) if node.name == "first" else ir.Neg(ir.Const(1))
            return ir.Getitem(self._operand(node), key, node.name)
        if node.name == "reverse" and not node.args and not node.kwargs:
            # Jinja's reverse outside a for's iterable: of a string
            # value[::-1] (see analyze, Getitem.of_filter)
            return ir.Getitem(self._seq(node.node), ir.Slice(None, None, ir.Const(-1)),
                              "reverse_str")
        if node.name == "format" and not node.kwargs and isinstance(node.node, nodes.Const) \
                and type(node.node.value) is str \
                and (e := self._percent(node.node.value, nodes.Tuple(list(node.args), "load"))) \
                is not None:
            # Jinja's do_format: soft_str(value) % args (of keywords a
            # mapping: not translated)
            return e
        if node.name == "format" and node.args and node.kwargs:
            # Jinja's FilterArgumentError, its operand, arguments evaluated
            # first (as of a wrong count, see _percent)
            evaluated = [self.expr(node.node), *(self.expr(a) for a in node.args),
                         *(self.expr(k.value) for k in node.kwargs)]
            return ir.BinOp("sub", ir.List(evaluated), ir.Const(0))
        args = self._call_args(node, _in_argument(node))
        assert args is not None
        if node.name == "center":  # Jinja's do_center: soft_str(value).center(width)
            given = dict(zip(("width",), args[0]))
            if len(args[0]) > 1 or any(k != "width" or k in given for k in args[1]):
                return ir.Unsupported(f"filter {node.name} with other arguments")
            given.update(args[1])
            return ir.Method("center", ir.Filter("string", self.expr(node.node)),
                             [given.get("width", ir.Const(80))])
        if node.name == "truncate":
            return self._truncate(node, args[0], args[1])
        # count: Jinja's length (the same filter function)
        name = {"count": "length", "e": "escape"}.get(node.name, node.name)
        return ir.Filter(name, self._operand(node), *args)

    def _truncate(self, node: nodes.Filter, args: list[ir.Expr],
                  kwargs: dict[str, ir.Expr]) -> ir.Expr:
        """``s | truncate(length, killwords, end, leeway)`` of constant
        arguments (Jinja's do_truncate, no str of s): ``s if s | length <=
        length + leeway else s[:length - len(end)] ~ end`` (killwords false:
        the cut's ``rsplit(" ", 1)[0]``), s bound once (Let); leeway the
        policy's if none (or not given).  Arguments failing Jinja's asserts
        (length < len(end), leeway < 0) not translated."""
        params = ("length", "killwords", "end", "leeway")
        given: dict[str, ir.Expr] = dict(zip(params, args))
        if len(args) > len(params) or any(k not in params or k in given for k in kwargs):
            return ir.Filter(node.name, self._operand(node), args, kwargs)
        given.update(kwargs)
        if not all(isinstance(x, ir.Const) for x in given.values()):
            return ir.Filter(node.name, self._operand(node), args, kwargs)
        vals = {k: cast(ir.Const, x).value for k, x in given.items()}
        length, end = vals.get("length", 255), vals.get("end", "...")
        leeway = vals.get("leeway")
        if leeway is None:
            leeway = DEFAULT_POLICIES["truncate.leeway"]
        if not isinstance(length, int) or not isinstance(end, str) \
                or not isinstance(leeway, int):  # (a bool: its int, as Python's)
            return ir.Filter(node.name, self._operand(node), args, kwargs)
        length, leeway = int(length), int(leeway)
        if length < len(end) or leeway < 0:
            return ir.Filter(node.name, self._operand(node), args, kwargs)
        assert node.node is not None
        self.temps += 1
        sym = ir.Sym(f"%truncate{self.temps}", initial=ir.Undefined())
        cut = ir.Getitem(ir.Name(sym), ir.Slice(None, ir.Const(length - len(end)), None))
        if not vals.get("killwords", False):
            cut = ir.Getitem(ir.Method("rsplit", cut, [ir.Const(" "), ir.Const(1)]),
                             ir.Const(0))
        fits = ir.Compare(ir.Filter("length", ir.Name(sym)),
                          [("lteq", ir.Const(length + leeway))])
        return ir.Let(sym, self.expr(node.node),
                      ir.CondExpr(fits, ir.Name(sym), ir.BinOp("add", cut, ir.Const(end))),
                      joined=True)

    def _operand(self, node: nodes.Filter) -> ir.Expr:
        """The operand of filter *node*: of a filter that only iterates it
        (_ITERATING) an operand ``x | reverse`` as a for's iterable (Jinja's
        reversed iterator: x[::-1] iterated, see Getitem.of_filter)."""
        inner = node.node
        if node.name in _ITERATING and isinstance(inner, nodes.Filter) \
                and inner.name == "reverse" and not inner.args and not inner.kwargs \
                and inner.node is not None and inner.dyn_args is None \
                and inner.dyn_kwargs is None:
            return ir.Getitem(self._seq(inner.node), ir.Slice(None, None, ir.Const(-1)),
                              "reverse")
        assert node.node is not None
        if node.name == "tojson" and isinstance(node.node, nodes.Call) \
                and self._is_range(node.node):  # (a range object: not JSON)
            return self.expr(node.node)
        return self._seq(node.node) if node.name in _SEQ_FILTERS else self.expr(node.node)

    def _default(self, node: nodes.Filter) -> ir.Expr:
        """``x | default(d, boolean)`` (Jinja's do_default): ``x if x is
        defined else d`` (boolean true: ``x if x else d``); x lowered for
        each use (its evaluation has no effect), d '' if not given.  d is
        Jinja's argument: evaluated also where x is taken (failing there
        too), as ``(d is defined or true)`` after x's test (the fold drops
        it where d cannot fail)."""
        params = ("default_value", "boolean")
        given: dict[str, nodes.Expr] = dict(zip(params, node.args))
        for k in node.kwargs:
            assert isinstance(k, nodes.Keyword)
            if k.key not in params or k.key in given:
                return ir.Unsupported(f"filter {node.name} with other arguments")
            given[k.key] = k.value
        if len(node.args) > len(params):
            return ir.Unsupported(f"filter {node.name} with other arguments")
        flag = given.get("boolean")
        if flag is not None and not isinstance(flag, nodes.Const):
            return ir.Unsupported(f"filter {node.name} of a boolean not a constant")
        assert node.node is not None
        d = given.get("default_value")
        default = ir.Const("") if d is None else self.expr(d)
        test = self.expr(node.node) if flag is not None and flag.value \
            else ir.Test("defined", self.expr(node.node))
        if d is not None and not isinstance(d, nodes.Const):
            test = ir.And(test, ir.Or(ir.Test("defined", self.expr(d)), ir.Const(True)))
        return ir.CondExpr(test, self.expr(node.node), default)

    def _expr_Call(self, node: nodes.Call) -> ir.Expr:
        if self._caller_here(node):
            return self._caller_call(node)
        if isinstance(node.node, nodes.Name) and node.node.name in self.macros:
            defs = self.macros[node.node.name]
            why = defs if isinstance(defs, str) else self._macro_bound(node.node.name)
            if why is None:
                return self._macro_call(node.node.name, node)
            if why != "expression Call":
                return ir.Unsupported(why)
        if isinstance(node.node, nodes.Name) and node.node.name == "namespace":
            bad = bool(node.args) or node.dyn_args is not None or node.dyn_kwargs is not None
            return ir.Namespace([(k.key, self.expr(k.value)) for k in node.kwargs], bad)
        if isinstance(node.node, nodes.Name) and node.node.name == "dict" \
                and isinstance(self.name("dict"), ir.Unsupported):
            # (Jinja's global: Python's dict)
            args = self._call_args(node)
            if args is None or len(args[0]) > 1 or len(node.kwargs) != len(args[1]):
                return ir.Unsupported("dict of other arguments")
            items = list(args[1].items())
            return ir.DictOf(args[0][0], items) if args[0] else ir.Dict(items)
        if self._is_range(node):  # (but of _seq: its items)
            r = self._seq(node)
            return ir.Range(r.args, value=True) if isinstance(r, ir.Range) else r
        if isinstance(node.node, nodes.Name) \
                and isinstance(self.name(node.node.name), ir.Function):
            fmt = node.args[0] if len(node.args) == 1 else None
            if node.kwargs or node.dyn_args is not None or node.dyn_kwargs is not None \
                    or not (isinstance(fmt, nodes.Const) and isinstance(fmt.value, str)):
                return ir.Unsupported(f"{node.node.name} of other than a constant format")
            return ir.Strftime(fmt.value)
        if isinstance(node.node, nodes.Getattr):  # a method
            args = self._call_args(node)
            if args is not None and node.node.attr == "get" and not args[1] \
                    and 1 <= len(args[0]) <= 2:
                return self._get(node.node.node, node.args)
            obj = self.expr(node.node.node) if args is not None \
                or node.node.attr in ("cycle", "changed") else None
            if node.node.attr == "cycle" and isinstance(obj, ir.LoopVar):
                return self._cycle(obj, node)
            if node.node.attr == "changed" and isinstance(obj, ir.LoopVar):
                return self._changed(obj, node)
            if args is not None and obj is not None and node.node.attr in _AFFIX_METHODS \
                    and len(node.args) == 1 and not node.kwargs \
                    and isinstance(node.args[0], nodes.Tuple):
                return self._affixes(node, obj)
            if args is not None and node.node.attr == "format" \
                    and isinstance(node.node.node, nodes.Const) \
                    and type(node.node.node.value) is str \
                    and len({k.key for k in node.kwargs}) == len(node.kwargs) \
                    and all(k.key.isascii() for k in node.kwargs) \
                    and (e := self._format(node.node.node.value, *args)) is not None:
                # (a keyword repeated: Jinja's SyntaxError; not ASCII: NFKC
                # in Python's source, not the field's)
                return e
            if args is not None and obj is not None:
                return ir.Method(node.node.attr, obj, *args)
        return ir.Unsupported("expression Call")

    def _affixes(self, node: nodes.Call, obj: ir.Expr) -> ir.Expr:
        """``s.startswith((a, b, ...))`` (``endswith``) of string constants:
        Python's, ``s.startswith(a) or s.startswith(b) or ...`` (each tried
        in order; *s* evaluated once: a temporary where it calls a macro or
        a filter, else read again: no effect, the same error); of ``()``:
        False (*s* tested with ``''``: of none, undefined Jinja's error)."""
        assert isinstance(node.node, nodes.Getattr) and isinstance(node.args[0], nodes.Tuple)
        name = node.node.attr
        affixes = [x.value for x in node.args[0].items
                   if isinstance(x, nodes.Const) and type(x.value) is str]
        if len(affixes) < len(node.args[0].items):
            return ir.Unsupported(f"{name} of a tuple of other than constant strings")
        if not affixes:
            return ir.And(ir.Method(name, obj, [ir.Const("")]), ir.Const(False))

        def pure(e: ir.Expr) -> bool:
            if isinstance(e, ir.Getattr):
                return pure(e.obj)
            if isinstance(e, ir.Getitem):
                return not e.of_filter and isinstance(e.key, ir.Const) and pure(e.obj)
            if isinstance(e, ir.BinOp):
                return pure(e.left) and pure(e.right)
            return isinstance(e, (ir.Const, ir.Name, ir.Item))
        if pure(obj):  # (each its own node: lowered again)
            e: ir.Expr = ir.Method(name, obj, [ir.Const(affixes[0])])
            for a in affixes[1:]:
                e = ir.Or(e, ir.Method(name, self.expr(node.node.node), [ir.Const(a)]))
            return e
        self.temps += 1
        sym = ir.Sym(f"%affix{self.temps}", initial=ir.Undefined())
        e = ir.Method(name, ir.Name(sym), [ir.Const(affixes[0])])
        for a in affixes[1:]:
            e = ir.Or(e, ir.Method(name, ir.Name(sym), [ir.Const(a)]))
        return ir.Let(sym, obj, e)

    def _get(self, obj: nodes.Expr, args: list[nodes.Expr]) -> ir.Expr:
        """``x.get(k, d)`` (Python's dict.get, d none if not given): of a
        mapping ``x[k] if k in x else d``; else the method (of a string, a
        list, none, undefined Jinja's error: not translated where reached).
        x, k and d evaluated once, in this order (a temporary unless a
        constant, a variable or a for's item; d as Python's argument: also
        where k is in x)."""
        lets: list[tuple[ir.Sym, ir.Expr]] = []

        def once(e: ir.Expr) -> ir.Expr:
            if isinstance(e, (ir.Const, ir.Name, ir.Item)):  # (read again: no effect)
                return e
            self.temps += 1
            sym = ir.Sym(f"%get{self.temps}", initial=ir.Undefined())
            lets.append((sym, e))
            return ir.Name(sym)
        x = once(self.expr(obj))
        k = once(self.expr(args[0]))
        default = ir.Const(None) if len(args) == 1 else once(self.expr(args[1]))
        body: ir.Expr = ir.CondExpr(
            ir.Test("mapping", x),
            ir.CondExpr(ir.Compare(k, [("in", x)]), ir.Getitem(x, k), default),
            ir.Method("get", x, [k] + ([] if len(args) == 1 else [default])))
        for sym, value in reversed(lets):
            body = ir.Let(sym, value, body)
        return body

    def _cycle(self, loop: ir.LoopVar, node: nodes.Call) -> ir.Expr:
        """``loop.cycle(a, ...)``: its argument at loop.index0 modulo their
        count (Jinja's LoopContext.cycle), all evaluated first, in order (a
        temporary unless a constant, a variable or a for's item: read again
        no effect); of no arguments (Jinja's error where reached), keywords,
        ``*`` / ``**`` arguments not translated."""
        if node.kwargs or node.dyn_args is not None or node.dyn_kwargs is not None \
                or not node.args:
            return ir.Unsupported("loop.cycle of no arguments, of keywords or of * / ** arguments")
        lets: list[tuple[ir.Sym, ir.Expr]] = []
        items: list[ir.Expr] = []
        for a in node.args:
            e = self.expr(a)
            if not isinstance(e, (ir.Const, ir.Name, ir.Item)):
                self.temps += 1
                sym = ir.Sym(f"%cycle{self.temps}", initial=ir.Undefined())
                lets.append((sym, e))
                e = ir.Name(sym)
            items.append(e)
        k = ir.BinOp("mod", ir.Getattr(loop, "index0"), ir.Const(len(items)))
        body = items[-1]
        for i in range(len(items) - 2, -1, -1):
            body = ir.CondExpr(ir.Compare(k, [("eq", ir.Const(i))]), items[i], body)
        for sym, value in reversed(lets):
            body = ir.Let(sym, value, body)
        return body

    def _changed(self, loop: ir.LoopVar, node: nodes.Call) -> ir.Expr:
        """``loop.changed(a, ...)``: whether its arguments (a list of them)
        differ from those of the loop's last call (Jinja's LoopContext:
        none at its start), they then its last: statements before the
        statement of the call (see stmt), where always evaluated in it
        (else not translated: a branch of ``a if c else b``, the right of
        ``and`` / ``or``, an ``elif``'s test, a for's test)."""
        memo = self.changed_of.get(id(node))
        if memo is not None:  # (lowered again: the one call)
            return memo
        if self.hoisted is None or self.lazy or node.kwargs or node.dyn_args is not None \
                or node.dyn_kwargs is not None or loop.loop.filtered:
            return ir.Unsupported("loop.changed where not always evaluated, of keywords, "
                                  "of * / ** arguments or of a recursive loop")
        last = self.changed_last.get(id(loop.loop))
        if last is None:
            self.temps += 1
            last = self.changed_last[id(loop.loop)] = ir.Sym(
                f"%changed{self.temps}", initial=ir.Const(None))
        self.temps += 1
        args = ir.Sym(f"%chargs{self.temps}", initial=ir.Undefined())
        value = ir.Sym(f"%chval{self.temps}", initial=ir.Undefined())
        self.hoisted += [ir.Set(args, ir.List([self.expr(a) for a in node.args], kept=True)),
                         ir.Set(value, ir.Compare(ir.Name(args), [("ne", ir.Name(last))])),
                         ir.Set(last, ir.Name(args))]
        e = self.changed_of[id(node)] = ir.Name(value)
        return e

    def _maybe_defined(self, name: str) -> bool:
        """Whether *name* is a macro (defined so far) whose definitions here
        maybe did not run: none in the branches of the call."""
        defs = self.macros.get(name)
        return isinstance(defs, list) and isinstance(self._macro(name), str)

    def _guarded_call(self, name: str, node: nodes.Call) -> ir.Stmt:
        """The output of a call of macro *name* where its definitions (in
        ifs) maybe did not run: the expansion of the one that ran (Jinja
        binds the name when a definition runs, the call reads it; those
        lowered so far ran before, exclusive ones never with this call),
        else the render fails (calling undefined).  An expansion's body as
        in the branch of its definition (it ran, the call after its if:
        so all of that branch did).  In a function (a macro calling itself)
        not translated: it reads no variable of the template."""
        if any(n in self.functions for n in self.expanding):
            return ir.Out(ir.Unsupported(f"macro {name} maybe not defined"))
        if name in self.expanding:  # (not seen by _recursive: its callees surely defined)
            return ir.Out(ir.Unsupported(f"macro {name} calling itself through one maybe"
                                         " not defined"))
        branches: list[tuple[ir.Expr, list[ir.Stmt]]] = []
        defs = self.macros[name]
        assert isinstance(defs, list)
        for b, macro in defs:
            if _exclusive(b, self.branch):
                continue
            call = self._macro_call(name, node, macro, b)
            branches.append((ir.Name(self.defined[id(macro)]), [ir.Out(call)]))
        return ir.If(branches, [ir.Raise()]) if branches else ir.Raise()

    def _macro_call(self, name: str, node: nodes.Call,
                    macro: nodes.Macro | str | None = None,
                    branch: _Branch | None = None, caller: tuple | None = None) -> ir.Expr:
        """A call of macro *name* (*macro*: its definition, else the one
        defined here): expanded (see the module); its arguments lowered
        here, its body in *branch* (else here)."""
        if macro is None:
            macro = self._macro(name)
        if isinstance(macro, str):
            return ir.Unsupported(macro)
        saved = self.branch
        try:
            return self._expand(name, node, macro, branch, caller)
        finally:
            self.branch = saved

    def _expand(self, name: str, node: nodes.Call, macro: nodes.Macro,
                branch: _Branch | None, caller: tuple | None = None) -> ir.Expr:
        """*caller*: of a call block, its node and the state there (see
        _caller_call)."""
        names = [a.name for a in macro.args]
        if node.dyn_args is not None or node.dyn_kwargs is not None or len(node.args) > len(names) \
                or any(k.key not in names[len(node.args):] for k in node.kwargs):
            return ir.Unsupported(f"macro {name} called with other arguments than its parameters")
        given = dict(zip(names, (self.expr(a) for a in node.args)))
        given.update((k.key, self.expr(k.value)) for k in node.kwargs)
        if branch is not None:
            self.branch = branch
        if (name in self.functions or self._recursive(name)) and len(self.macros[name]) > 1:
            return ir.Unsupported(f"macro {name} defined twice")  # (one function per name)
        if name in self.functions or self._recursive(name):
            return self._fn_call(name, macro, given)
        scope = _Scope({})
        top = self.scopes[0] if not self.expanding else self.tops[-1]
        saved, self.scopes = self.scopes, [scope]
        self.expanding.append(name)
        self.tops.append(top)
        self.callers.append(caller)
        self.specials.append(find_undeclared(macro.body, _SPECIAL))
        defaults = dict(zip(names[len(names) - len(macro.defaults):], macro.defaults))
        params = []
        for n in names:  # a default: evaluated in the macro (the parameters before it)
            arg = given[n] if n in given else self.expr(defaults[n]) if n in defaults \
                else ir.Undefined()
            params.append(ir.Sym(n, initial=arg))
            scope.syms[n] = params[-1]
        for n in _sets(macro.body):
            if n not in scope.syms:
                scope.syms[n] = self._local(n, scope)
        # (in Jinja's order: the positional ones, the keyword ones as
        # written, then the defaults)
        args = [*given.values(), *(p.initial for p in params if p.name not in given
                                   and p.initial is not None
                                   and not isinstance(p.initial, ir.Undefined))]
        body = self.block(macro.body)
        self.expanding.pop()
        self.tops.pop()
        self.callers.pop()
        self.specials.pop()
        self.scopes = saved
        lead = next((i for i, a in enumerate(args) if not isinstance(a, ir.Const)), len(args))
        self.calls += 1
        return ir.MacroCall(name, params, args, body, lead)

    def _recursive(self, name: str) -> bool:
        """Whether macro *name* calls itself: its body or a macro it calls
        (defined so far) a call of it."""
        seen, todo = {name}, [name]
        while todo:
            at = todo.pop()
            macro = self._macro(at) if at in self.macros else None
            if not isinstance(macro, nodes.Macro):
                continue
            for call in macro.find_all(nodes.Call):
                callee = call.node.name if isinstance(call.node, nodes.Name) else None
                if callee == name:
                    return True
                if callee in self.macros and callee not in seen:
                    seen.add(callee)
                    todo.append(callee)
        return False

    def _fn_call(self, name: str, macro: nodes.Macro, given: dict[str, ir.Expr]) -> ir.Expr:
        """A call of macro *name* calling itself (*given*: its arguments by
        parameter): its function, lowered at the first call."""
        names = [a.name for a in macro.args]
        defaults = dict(zip(names[len(names) - len(macro.defaults):], macro.defaults))
        args: list[ir.Expr] = []
        for n in names:
            default = defaults.get(n)
            if n in given:
                args.append(given[n])
            elif default is None:
                args.append(ir.Undefined())
            elif isinstance(default, nodes.Const):
                args.append(ir.Const(default.value))
            else:
                return ir.Unsupported(f"macro {name} with a default not a constant")
        defs = self.macros[name]
        if isinstance(defs, str) or len(defs) != 1:  # (one function per name)
            return ir.Unsupported(f"macro {name} defined twice")
        fn = self.functions.get(name)
        if fn is None:
            fn = self.functions[name] = ir.Macro(name)
            scope = _Scope({})
            # (its body for all calls: as in the branches of its definition,
            # where every call is (see _macro); a macro it calls defined
            # in an if there maybe not defined)
            saved, self.scopes = self.scopes, [scope]
            branch, self.branch = self.branch, defs[0][0]
            self.expanding.append(name)
            self.tops.append(None)
            self.callers.append(None)  # (a caller in it: not translated)
            self.specials.append(find_undeclared(macro.body, _SPECIAL))
            for i, n in enumerate(names):
                fn.params.append(ir.Sym(n, initial=ir.Param(fn, i)))
                scope.syms[n] = fn.params[-1]
            for n in _sets(macro.body):
                if n not in scope.syms:
                    if n in self.macro_names:
                        # (a set maybe not run: the Macro object read, its
                        # initial is not translated as a value)
                        self.expanding.pop()
                        self.tops.pop()
                        self.callers.pop()
                        self.specials.pop()
                        self.scopes, self.branch = saved, branch
                        del self.functions[name]
                        return ir.Unsupported(f"macro {n} as a value")
                    scope.syms[n] = self._local(n, scope)
            fn.body = self.block(macro.body)
            self.expanding.pop()
            self.tops.pop()
            self.callers.pop()
            self.specials.pop()
            self.scopes, self.branch = saved, branch
        self.calls += 1
        return ir.FnCall(fn, args)

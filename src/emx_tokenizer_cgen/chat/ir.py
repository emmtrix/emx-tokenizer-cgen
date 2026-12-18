"""The intermediate representation of a chat template.

:mod:`.lower` translates jinja2's syntax tree to it; :mod:`.emit`
translates it to C.  It differs from the syntax tree in what the front end
has decided already:

* names are resolved to symbols (:class:`Sym`) under Jinja's scoping: a
  name set in a ``for`` body is the body's own symbol, starting each
  iteration with the value of the enclosing symbol of that name
  (:attr:`Sym.outer`); the template's globals (``messages``,
  ``add_generation_prompt``, the special tokens, ``tools``) are nodes of
  their own;
* ``elif`` chains are one :class:`If` with several branches;
* what the front end does not know is an :class:`Unsupported` node, not an
  exception: it is refused only where it is translated (not in a branch
  the translation leaves out).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields


class TemplateUnsupported(Exception):
    """A construct of the template the translation does not support yet."""


@dataclass(eq=False)
class Sym:
    """A template variable: one per name and scope (the template, a for
    body).  Before its first set it has the value of *outer*, the symbol of
    the same name in the enclosing scope, if any, else *initial*: what the
    name means there (undefined, a global, the for's target or ``loop``)."""

    name: str
    outer: Sym | None = None
    initial: Expr | None = None

    def __repr__(self) -> str:
        return f"Sym({self.name})"


# --- expressions ---------------------------------------------------------


@dataclass(eq=False)
class Expr:
    """An expression."""


@dataclass(eq=False)
class Const(Expr):
    value: str | int | float | bool | None  # (a float: finite)


@dataclass(eq=False)
class Undefined(Expr):
    """Jinja's undefined value (a special token the config does not name)."""


@dataclass(eq=False)
class Messages(Expr):
    """``messages``."""


@dataclass(eq=False)
class AddGenerationPrompt(Expr):
    """``add_generation_prompt``."""


@dataclass(eq=False)
class RaiseException(Expr):
    """``raise_exception`` (only called by an output: :class:`Raise`)."""


@dataclass(eq=False)
class Tools(Expr):
    """The caller's ``tools`` (see the C API): none or the JSON array."""


@dataclass(eq=False)
class Function(Expr):
    """A function transformers passes (``strftime_now``) as a value."""

    name: str


@dataclass(eq=False)
class Range(Expr):
    """``range(stop)`` / ``range(start, stop[, step])`` (the sandbox's
    safe_range: Python's range of at most MAX_RANGE items); of *value*
    Jinja's range object (output, ==, ...: translated only where it fails),
    else only its items taken (*of_for*: a for's iterable, else the list of
    its ints)."""

    args: list[Expr]
    value: bool = False
    of_for: bool = False


@dataclass(eq=False)
class Strftime(Expr):
    """``strftime_now(fmt)`` of a constant format: the caller's date (see
    the C API) formatted as Python's ``strftime``."""

    fmt: str


@dataclass(eq=False)
class Name(Expr):
    sym: Sym


@dataclass(eq=False)
class LoopVar(Expr):
    """``loop`` of the for *loop*."""

    loop: For


@dataclass(eq=False)
class Item(Expr):
    """The target of the for *loop* (its current item)."""

    loop: For


@dataclass(eq=False)
class Getattr(Expr):
    obj: Expr
    attr: str


@dataclass(eq=False)
class Method(Expr):
    """``obj.name(args, kwargs)``: a method call."""

    name: str
    obj: Expr
    args: list[Expr] = field(default_factory=list)
    kwargs: dict[str, Expr] = field(default_factory=dict)


@dataclass(eq=False)
class Getitem(Expr):
    obj: Expr
    key: Expr
    # "first" / "last": of ``| first`` (key 0), ``| last`` (key -1); Jinja's
    # the same only of a sequence (see analyze); "reverse": of a for's
    # iterable ``x | reverse`` (key ``[::-1]``), the same iterated only of
    # the messages, a list (of undefined: no items); "reverse_str": ``x |
    # reverse`` elsewhere, the same only of a string (of anything else
    # Jinja's reversed iterator: its repr); "reverse_jstr": such one where
    # Jinja takes its str (output, ``~``), of a value of the tools too (of
    # a list, an object its iterator's repr, an address: the render fails)
    of_filter: str = ""


@dataclass(eq=False)
class Slice(Expr):
    start: Expr | None
    stop: Expr | None
    step: Expr | None


@dataclass(eq=False)
class BinOp(Expr):
    """*op*: jinja2's name of the operator (``add``, ``sub``, ...);
    *const_left*: whether *left* is a constant in the template (see
    first_call; set where built, kept by the folding: the analysis and the
    translation see the same); *read_left*: whether *left* reads a variable
    the call evaluated first in *right* does not set (see _read_before; so
    set and kept)."""

    op: str
    left: Expr
    right: Expr
    const_left: bool | None = None
    read_left: bool | None = None

    def __post_init__(self) -> None:
        if self.const_left is None:
            self.const_left = _constant(self.left)
        if self.read_left is None:
            self.read_left = _read_before(self.left, self.right)


@dataclass(eq=False)
class Neg(Expr):
    operand: Expr


@dataclass(eq=False)
class Compare(Expr):
    """*const_left*: as BinOp's."""

    left: Expr
    ops: list[tuple[str, Expr]]
    const_left: bool | None = None

    def __post_init__(self) -> None:
        if self.const_left is None:
            self.const_left = _constant(self.left)


@dataclass(eq=False)
class Not(Expr):
    operand: Expr


@dataclass(eq=False)
class And(Expr):
    left: Expr
    right: Expr


@dataclass(eq=False)
class Or(Expr):
    left: Expr
    right: Expr


@dataclass(eq=False)
class CondExpr(Expr):
    """``then if test else else_`` (no else: undefined)."""

    test: Expr
    then: Expr
    else_: Expr


@dataclass(eq=False)
class Let(Expr):
    """*body* with *sym* bound to *value*, evaluated once before it (a
    temporary of the lowering: no name of the template)."""

    sym: Sym
    value: Expr
    body: Expr
    joined: bool = False  # (a + of strings joined once: of reads each joining it)


@dataclass(eq=False)
class Test(Expr):
    name: str
    operand: Expr
    args: list[Expr] = field(default_factory=list)
    kwargs: dict[str, Expr] = field(default_factory=dict)


@dataclass(eq=False)
class Filter(Expr):
    name: str
    operand: Expr
    args: list[Expr] = field(default_factory=list)
    kwargs: dict[str, Expr] = field(default_factory=dict)
    of_concat: bool = False  # string: of ``~`` (Python's str, not Jinja's filter)


@dataclass(eq=False)
class List(Expr):
    """A list literal ``[a, ...]`` (*kept*: kept from one iteration of a
    for to the next, loop.changed's arguments)."""

    items: list[Expr]
    kept: bool = False


@dataclass(eq=False)
class Dict(Expr):
    """A dict literal ``{'k': a, ...}`` (its keys string constants, each
    once)."""

    items: list[tuple[str, Expr]]


@dataclass(eq=False)
class DictOf(Expr):
    """``dict(base, k=a, ...)``: Python's dict of *base* (a mapping),
    updated by the keyword arguments (string keys, each once)."""

    base: Expr
    items: list[tuple[str, Expr]]


@dataclass(eq=False)
class Namespace(Expr):
    """``namespace(a=x, ...)``; *bad*: it has positional or ``*`` / ``**``
    arguments."""

    attrs: list[tuple[str, Expr]]
    bad: bool = False


@dataclass(eq=False)
class MacroCall(Expr):
    """A call of macro *name*, expanded inline (per call: the analysis sees
    it in its context): its value is the output of *body* (a string).
    *params*: its parameters, each a symbol whose initial is its argument
    (call by name: the arguments cannot assign); *args*: the arguments,
    evaluated at the call (in Jinja's order: the positional ones, the
    keyword ones as written, the defaults; the same nodes as the
    parameters' initials); *lead*: how many of them are constants in the
    template, first (see first_calls; not of folding: the analysis and the
    translation see the same)."""

    name: str
    params: list[Sym]
    args: list[Expr]
    body: list[Stmt]
    lead: int = 0


@dataclass(eq=False)
class Macro:
    """A macro calling itself (directly or through another), translated as
    a function: its body lowered once, in a scope of its own (its
    parameters, each a symbol whose initial is its :class:`Param`, and the
    names it sets)."""

    name: str
    params: list[Sym] = field(default_factory=list)
    body: list[Stmt] = field(default_factory=list)


@dataclass(eq=False)
class Param(Expr):
    """Parameter *index* of macro function *macro*: the argument of the
    call."""

    macro: Macro
    index: int


@dataclass(eq=False)
class FnCall(Expr):
    """A call of macro function *macro*: its value the output of its body
    (a string); *args*: one per parameter (a default: its constant; none
    given: undefined)."""

    macro: Macro
    args: list[Expr]


@dataclass(eq=False)
class Unsupported(Expr):
    """A construct the translation does not know (yet): *reason*; *jinja*:
    the jinja2 node type it was lowered from (for messages)."""

    reason: str
    jinja: str = ""


# --- statements ----------------------------------------------------------


class Stmt:
    """A statement."""


@dataclass(eq=False)
class Text(Stmt):
    """Template text (or a string literal output): its UTF-8 bytes."""

    data: bytes


@dataclass(eq=False)
class Out(Stmt):
    """``{{ expr }}``."""

    expr: Expr


@dataclass(eq=False)
class Raise(Stmt):
    """``{{ raise_exception(...) }}``: the render fails."""


@dataclass(eq=False)
class Set(Stmt):
    sym: Sym
    expr: Expr


@dataclass(eq=False)
class SetAttr(Stmt):
    """``{% set ns.attr = expr %}``; *sym*: the namespace's symbol, None if
    the name is not set in the template."""

    sym: Sym | None
    name: str
    attr: str
    expr: Expr


@dataclass(eq=False)
class If(Stmt):
    """``if`` / ``elif`` (*branches*: test and body) / ``else``."""

    branches: list[tuple[Expr, list[Stmt]]]
    orelse: list[Stmt]


@dataclass(eq=False)
class For(Stmt):
    """``{% for target in iter if test %}``; *locals*: the symbols set in
    the body (its scope); *test*: the items' filter (of the target and the
    outer scope: ``loop`` the outer for's; an ``else`` block lowered to a
    flag the body's end clears).  Not translated yet: *filtered*
    (``recursive``), *tuple_target* (but of
    names, *unpack* of them: the item's elements, ``Item[k]``).  *selected*:
    over a ``selectattr``/``rejectattr`` (its test in *test*): of a falsy
    iter no items, as Jinja's select."""

    iter: Expr
    body: list[Stmt] = field(default_factory=list)
    locals: list[Sym] = field(default_factory=list)
    filtered: bool = False
    tuple_target: bool = False
    unpack: int = 0
    test: Expr | None = None
    selected: bool = False


@dataclass(eq=False)
class Break(Stmt):
    pass


@dataclass(eq=False)
class Continue(Stmt):
    pass


@dataclass(eq=False)
class UnsupportedStmt(Stmt):
    reason: str


def leaves_loop(stmts: list[Stmt]) -> bool:
    """*stmts* hold a break or continue not of a loop in them (one of the
    loop enclosing them)."""
    for s in stmts:
        if isinstance(s, (Break, Continue)):
            return True
        if isinstance(s, If) and (any(leaves_loop(b) for _, b in s.branches)
                                  or leaves_loop(s.orelse)):
            return True
    return False


def exprs(e: Expr):
    """*e* and its subexpressions (of a macro call: its arguments and the
    expressions of its body)."""
    yield e
    if isinstance(e, MacroCall):  # (the parameters' initials: what the C reads)
        for a in [*e.args, *(p.initial for p in e.params if p.initial is not None)]:
            yield from exprs(a)
        for s in walk(e.body):
            for x in stmt_exprs(s):
                yield from exprs(x)
        return
    for f in fields(e):
        x = getattr(e, f.name)
        if isinstance(x, Expr):
            yield from exprs(x)
        elif isinstance(x, list):
            for a in x:
                yield from exprs(a[1] if isinstance(a, tuple) else a)
        elif isinstance(x, dict):
            for a in x.values():
                yield from exprs(a)


def stmt_exprs(s: Stmt):
    """The expressions of *s* itself (not of the statements in it)."""
    if isinstance(s, (Out, Set, SetAttr)):
        yield s.expr
    elif isinstance(s, If):
        for test, _ in s.branches:
            yield test
    elif isinstance(s, For):
        yield s.iter
        if s.test is not None:
            yield s.test


def _constant(e: Expr) -> bool:
    """*e* a constant, also as a string (``~``'s operand, lowered so).
    Of the template, where an operator is built (a constant the folding
    makes, e.g. of a variable, is not one before the analysis)."""
    while isinstance(e, Filter) and e.name == "string" and not e.args and not e.kwargs:
        e = e.operand
    return isinstance(e, Const)


def first_call(e: Expr) -> MacroCall | None:
    """The macro call Jinja evaluates first in *e*, before anything else
    of it (on the path of the operands evaluated first: a filter's, a
    test's, an attribute's object, the left of an operator, the test of a
    conditional, a temporary's value; the right of an operator after a
    left one constant in the template, both evaluated always: a
    constant's evaluation nothing to come before; after a left one
    reading a variable, or an attribute of one, where the call of the
    right sets no namespace attribute but of one it makes: the read the
    same before and after it), the first item of a list literal, if any."""
    while True:
        if isinstance(e, MacroCall):
            return e
        if isinstance(e, (Filter, Test, Neg, Not)):
            e = e.operand
        elif isinstance(e, (Getattr, Getitem, Method)):
            e = e.obj
        elif isinstance(e, BinOp) and (e.const_left or e.read_left):
            e = e.right
        elif isinstance(e, List) and e.items:
            e = e.items[0]
        elif isinstance(e, Compare) and e.const_left:
            e = e.ops[0][1]
        elif isinstance(e, (BinOp, Compare, And, Or)):
            e = e.left
        elif isinstance(e, CondExpr):
            e = e.test
        elif isinstance(e, Let):
            e = e.value
        else:
            return None


def _read_before(left: Expr, right: Expr) -> bool:
    """*left* a variable's read (of an attribute of one), its value the
    same after the call evaluated first in *right* (see first_call): that
    call (its arguments, the calls in its body) sets no namespace attribute
    but of a namespace the call makes itself (a macro's parameters, its
    caller's variables, read only)."""
    while isinstance(left, Filter) and left.name == "string" and not left.args and not left.kwargs:
        left = left.operand  # (``~``'s operand, lowered so)
    while isinstance(left, Getattr):
        left = left.obj
    call = first_call(right) if isinstance(left, (Name, Item)) else None
    if call is None:
        return False
    sets: dict[Sym, list[Expr]] = {}
    attrs: list[Sym | None] = []
    todo: list[MacroCall | FnCall] = [call]
    seen: set[int] = set()
    while todo:  # (each call's body once: a macro function's calls itself)
        x = todo.pop()
        body, key = (x.body, id(x)) if isinstance(x, MacroCall) else (x.macro.body, id(x.macro))
        if key in seen:
            continue
        seen.add(key)
        for e in x.args:
            todo.extend(c for c in exprs(e) if isinstance(c, (MacroCall, FnCall)))
        for s in walk(body):
            if isinstance(s, Set):
                sets.setdefault(s.sym, []).append(s.expr)
            elif isinstance(s, SetAttr):
                attrs.append(s.sym)
            for e in stmt_exprs(s):
                todo.extend(c for c in exprs(e) if isinstance(c, (MacroCall, FnCall)))
    return all(sym is not None and _own_namespace(sym, sets) for sym in attrs)


def _own_namespace(sym: Sym, sets: dict[Sym, list[Expr]]) -> bool:
    """*sym* a namespace a call makes (*sets*: the values its variables are
    set to in it): set to one only, as the scopes it starts from (*outer*,
    a for's body in it), the first of them undefined where it starts (not
    a parameter, not one of the template; its attribute set before that
    Jinja's error)."""
    while True:
        if not all(isinstance(v, Namespace) for v in sets.get(sym, [])):
            return False
        if sym.outer is None:
            return sym in sets and isinstance(sym.initial, Undefined)
        sym = sym.outer


def first_calls(e: Expr) -> list[MacroCall]:
    """The macro calls Jinja evaluates first in *e*, in its order: the one
    of :func:`first_call`, before it the one evaluated first in its first
    argument not a constant in the template (a call's arguments evaluated
    before its body, in order; a constant's evaluation nothing to come
    before), and so on."""
    calls = []
    call = first_call(e)
    while call is not None:
        calls.append(call)
        call = first_call(call.args[call.lead]) if call.lead < len(call.args) else None
    return calls[::-1]


def walk(stmts: list[Stmt]):
    """Every statement of *stmts*, nested ones included, in program order."""
    for s in stmts:
        yield s
        if isinstance(s, If):
            for _, body in s.branches:
                yield from walk(body)
            yield from walk(s.orelse)
        elif isinstance(s, For):
            yield from walk(s.body)


def walk_deep(stmts: list[Stmt]):
    """As :func:`walk`, and after each statement those of the bodies of the
    macro calls in its expressions (expanded inline: each call's own)."""
    for s in walk(stmts):
        yield s
        for x in stmt_exprs(s):
            for a in exprs(x):
                if isinstance(a, MacroCall):
                    yield from walk(a.body)

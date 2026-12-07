"""Constant folding and dead-code elimination over the IR, from the values
of :mod:`.analyze`.

* An expression with one known scalar value that cannot fail becomes a
  constant (its operands are not evaluated: they cannot fail either).
* An output of a constant becomes text (Jinja's str() of it: ``True``,
  ``None``, ``3``).
* ``a if c else b`` with *c* known becomes the branch taken (*c* is a
  condition: only its truth value used);
* ``a and b`` / ``a or b`` whose left operand decides (and cannot fail)
  become the operand Jinja returns; as a condition (only its truth value
  used: an ``if``'s test, and the ``and`` / ``or`` / ``not`` operands in
  it) ``a and b`` with *b* known true (``a or b``: false) becomes *a*.
* ``x | string`` of a string *x* (that cannot fail) becomes *x*.
* An ``if`` branch whose test is known false is removed; known true, it
  becomes the else and the branches after it are removed.  A test that
  may fail stays (evaluated), its branch emptied if known false, the
  branches after it removed if known true.
* A ``for`` over undefined or an empty selection is removed (no items),
  over none it becomes a raise (not iterable).
* A statement whose expression always fails (``undefined[0]``, an
  operand of it) becomes a raise (one in a part of it, a conditional's
  branch, the right operand of and / or, is left: the C translation
  refuses it); an ``if`` branch whose test always fails
  becomes a raise in place of it and the branches after it.
* A dead store is removed: a ``set`` of a variable never read (or of an
  attribute of such a namespace) whose value cannot fail.

An expression the analysis did not reach (its value unknown) is left as
is.
"""

from __future__ import annotations

import dataclasses

from . import ir
from .analyze import Values
from .domain import V
from .runtime import LITERAL_MAX


class Folding:
    def __init__(self, values: Values):
        self.values = values
        self.keep: set[ir.Expr] = set()  # not to be folded (see block)
        self.functions: set[ir.Macro] = set()  # macro functions folded (once)

    def _decided(self, e: ir.Expr) -> bool | None:
        """*e*'s truth value, if known and *e* cannot fail."""
        v = self.values.get(e)
        return None if v is None or v.err else v.truth()

    def expr(self, e: ir.Expr) -> ir.Expr:
        v = self.values.get(e)
        if isinstance(e, ir.Slice):  # (no value of its own) its bounds folded
            old = (e.start, e.stop, e.step)
            new = tuple(None if x is None else self.expr(x) for x in old)
            return e if new == old else ir.Slice(*new)
        if v is None:
            return e
        if not v.err and v.exact() and e not in self.keep and not _acts(e):
            c = _constant(v)
            if c is not None:
                self.values[c] = v
                return c
        if isinstance(e, ir.CondExpr):
            t = self._decided(e.test)
            if t is not None and _drops(e, e.test, e.then if t else e.else_):
                t = None
            if t is not None:  # one branch taken
                return self.expr(e.then if t else e.else_)
            w = self.values.get(e.test)
            known = None if w is None else w.truth()
            if known is not None:  # decided where it does not fail: the test kept (its
                taken = self.expr(e.then if known else e.else_)  # error), one branch
                new = ir.CondExpr(self.cond(e.test), taken, taken)
                self.values[new] = v
                return new
            new = ir.CondExpr(self.cond(e.test), self.expr(e.then), self.expr(e.else_))
            self.values[new] = v
            return new
        if isinstance(e, ir.Let):  # without the temporary where no read of it is left
            value, body = self.expr(e.value), self.expr(e.body)
            if not any(isinstance(x, ir.Name) and x.sym is e.sym for x in _exprs(body)) \
                    and (w := self.values.get(e.value)) is not None and not w.err \
                    and not _drops(e, e.value, body):
                return body
            new = ir.Let(e.sym, value, body)
            self.values[new] = v
            return new
        if isinstance(e, (ir.And, ir.Or)):
            t = self._decided(e.left)
            if t is not None and t != isinstance(e, ir.Or) and _drops(e, e.left, e.right):
                t = None
            if t is not None:  # the left operand decides, or the right is the value
                return self.expr(e.left if t == isinstance(e, ir.Or) else e.right)
        if isinstance(e, ir.Filter) and e.name == "string" and not e.args and not e.kwargs:
            w = self.values.get(e.operand)  # of a string: the string itself
            if w is not None and not w.err and w.kinds == {"str"}:
                return self.expr(e.operand)
        if isinstance(e, ir.MacroCall):  # its body folded (in the context of this call)
            new = ir.MacroCall(e.name, e.params, [self.expr(a) for a in e.args],
                               self.block(e.body))
            self.values[new] = v
            return new
        if isinstance(e, ir.FnCall) and e.macro not in self.functions:  # its body once
            self.functions.add(e.macro)
            e.macro.body = self.block(e.macro.body)
        return self._children(e)

    def cond(self, e: ir.Expr) -> ir.Expr:
        """*e* where only its truth value is used."""
        if e not in self.values:  # not reached (a short-circuit's right operand)
            return e
        if isinstance(e, (ir.And, ir.Or)) and self._decided(e.left) is None \
                and self._decided(e.right) == isinstance(e, ir.And) and not _acts(e.right):
            return self.cond(e.left)
        if isinstance(e, (ir.And, ir.Or)) and self._decided(e.left) is None:
            new = type(e)(self.cond(e.left), self.cond(e.right))
            self.values[new] = self.values[e]
            return new
        if isinstance(e, ir.Not) and e in self.values and self._decided(e) is None:
            new = ir.Not(self.cond(e.operand))
            self.values[new] = self.values[e]
            return new
        return self.expr(e)

    def _children(self, e: ir.Expr) -> ir.Expr:
        changes = {}
        for f in dataclasses.fields(e):
            x = getattr(e, f.name)
            if isinstance(x, ir.Expr):
                y = self.expr(x)
            elif isinstance(x, list) and x and isinstance(x[0], tuple):
                y = [(k, self.expr(a)) for k, a in x]
            elif isinstance(x, list):
                y = [self.expr(a) for a in x]
            elif isinstance(x, dict):
                y = {k: self.expr(a) for k, a in x.items()}
            else:
                continue
            if y != x:
                changes[f.name] = y
        if not changes:
            return e
        new = dataclasses.replace(e, **changes)
        self.values[new] = self.values[e]
        return new

    def block(self, stmts: list[ir.Stmt]) -> list[ir.Stmt]:
        out: list[ir.Stmt] = []
        for s in stmts:
            out += self.stmt(s)
        return out

    def _fails(self, e: ir.Expr) -> bool:
        v = self.values.get(e)
        return v is not None and v.fails()

    def stmt(self, s: ir.Stmt) -> list[ir.Stmt]:
        if isinstance(s, (ir.Out, ir.Set, ir.SetAttr)) and self._fails(s.expr) \
                or isinstance(s, ir.For) and self._fails(s.iter):
            return [ir.Raise()]
        if isinstance(s, ir.Out):
            e = self.expr(s.expr)
            if isinstance(e, ir.Const):  # Jinja's str() of it
                return [ir.Text(str(e.value).encode("utf-8"))]
            return [ir.Out(e)]
        if isinstance(s, ir.Set):
            return [ir.Set(s.sym, self.expr(s.expr))]
        if isinstance(s, ir.SetAttr):
            # The C translation grows a string by its form ns.a = ns.a + ...
            # (of ints: a sum like any other):
            # its first operand stays a read of the attribute.
            first = _first_operand(s.expr)
            v = self.values.get(s.expr)
            if isinstance(first, ir.Getattr) and isinstance(first.obj, ir.Name) \
                    and (first.obj.sym.name, first.attr) == (s.name, s.attr) \
                    and (v is None or v.kinds != {"int"}):
                self.keep.add(first)
                self.keep.add(s.expr)
                e = s.expr
                while isinstance(e, ir.BinOp) and e.op == "add":
                    self.keep.add(e)
                    e = e.left
                self.keep.add(e)  # (a string filter of it: of ~)
            new = ir.SetAttr(s.sym, s.name, s.attr, self.expr(s.expr))
            if s in self.values:  # its target's value
                self.values[new] = self.values[s]
            return [new]
        if isinstance(s, ir.If):
            return self._if(s)
        if isinstance(s, ir.For):
            return self._for(s)
        return [s]

    def _if(self, s: ir.If) -> list[ir.Stmt]:
        branches = []
        orelse: list[ir.Stmt] = s.orelse
        for test, body in s.branches:
            if self._fails(test):  # the rest is not reached
                orelse = [ir.Raise()]
                break
            v = self.values.get(test)
            t = None if v is None else v.truth()
            if t is not None and v is not None and (v.err or _acts(test)):
                # decided where it does not fail (or kept for a call's effects)
                branches.append((self.cond(test), self.block(body) if t else []))
                if t:  # the rest is not taken
                    orelse = []
                    break
                continue
            if t is False:  # never taken
                continue
            if t is True:  # always taken: the else of the branches before it
                orelse = body
                break
            branches.append((self.cond(test), self.block(body)))
        orelse = self.block(orelse)
        if not branches:
            return orelse
        return [ir.If(branches, orelse)]

    def _for(self, s: ir.For) -> list[ir.Stmt]:
        v = self.values.get(s.iter)
        if v is not None and not v.err and not s.else_:  # an else would render
            if v.kinds == {"undefined"} or v.kinds == {"sel"} and v.value == () \
                    or v.kinds == {"range"} and v.lo > v.hi:  # no items
                return []
            if v.kinds == {"none"}:
                return [ir.Raise()]
        s.iter = self.expr(s.iter)
        if s.test is not None:
            t = self._decided(s.test)
            if self._fails(s.test):  # Jinja's error at the first item
                s.test = None
                s.body = [ir.Raise()]
                return [s]
            if t is True:  # every item passes (the test cannot fail)
                s.test = None
            else:
                s.test = self.cond(s.test)
        s.body = self.block(s.body)
        return [s]


def _first_operand(e: ir.Expr) -> ir.Expr:
    """The first operand of a + b + ... (through a ``string`` filter of it,
    as ``~`` lowers)."""
    while isinstance(e, ir.BinOp) and e.op == "add":
        e = e.left
    if isinstance(e, ir.Filter) and e.name == "string" and not e.args and not e.kwargs:
        e = e.operand
    return e


def _constant(v: V) -> ir.Expr | None:
    if v.kinds == {"undefined"}:
        return ir.Undefined()
    if isinstance(v.value, str) and len(v.value.encode("utf-8")) > LITERAL_MAX:
        return None  # left to the C translation (it puts long text in pieces)
    assert v.value is None or isinstance(v.value, (str, int))  # (exact: a scalar)
    return ir.Const(v.value)


def _exprs(e: ir.Expr):
    """*e* and its subexpressions (of a macro call: its arguments and the
    expressions of its body)."""
    yield e
    if isinstance(e, ir.MacroCall):  # (the parameters' initials: what the C reads)
        for a in [*e.args, *(p.initial for p in e.params if p.initial is not None)]:
            yield from _exprs(a)
        for s in ir.walk(e.body):
            for x in _stmt_exprs(s):
                yield from _exprs(x)
        return
    for f in dataclasses.fields(e):
        x = getattr(e, f.name)
        if isinstance(x, ir.Expr):
            yield from _exprs(x)
        elif isinstance(x, list):
            for a in x:
                yield from _exprs(a[1] if isinstance(a, tuple) else a)
        elif isinstance(x, dict):
            for a in x.values():
                yield from _exprs(a)


def _stmt_exprs(s: ir.Stmt):
    if isinstance(s, (ir.Out, ir.Set, ir.SetAttr)):
        yield s.expr
    elif isinstance(s, ir.If):
        for test, _ in s.branches:
            yield test
    elif isinstance(s, ir.For):
        yield s.iter
        if s.test is not None:
            yield s.test


def _read(syms: set[ir.Sym], sym: ir.Sym | None) -> None:
    """Add *sym* to *syms*: read, and so its outer symbols (a for body's
    symbol read before it is set has its outer one's value)."""
    while sym is not None and sym not in syms:
        syms.add(sym)
        sym = sym.outer


def _drops(e: ir.Expr, dropped: ir.Expr, kept: ir.Expr) -> bool:
    """Whether folding *e* to *kept* (its operand), *dropped* not evaluated,
    changes the effects: *dropped* acts (see _acts), or a call of *kept*
    acting would be the one evaluated first (see ir.first_call) where in *e*
    it is not (the analysis evaluated the rest before its effects)."""
    call = ir.first_call(kept)
    return _acts(dropped) or call is not None and _effects(call.body) \
        and ir.first_call(e) is not call


def _acts(e: ir.Expr) -> bool:
    """Evaluating *e* acts beyond its value: a macro call (a set block) in it
    of a body with effects (see _effects; kept, not folded to its value)."""
    return any(isinstance(x, ir.MacroCall) and _effects(x.body) for x in _exprs(e))


def _effects(stmts: list[ir.Stmt]) -> bool:
    """*stmts* (a macro's or set block's body) act beyond their output: a
    namespace attribute set, a construct not translated (at any depth), a
    break or continue not of a loop in them."""
    return ir.leaves_loop(stmts) or any(
        isinstance(s, (ir.SetAttr, ir.UnsupportedStmt)) for s in ir.walk(stmts))


class _DeadStores:
    """Removes a ``set`` of a symbol never read, and a ``set`` of an
    attribute of a namespace whose symbol is never read, where the value
    (and the namespace) cannot fail."""

    def __init__(self, values: dict, stmts: list[ir.Stmt]):
        self.values = values
        self.removed = False
        self.read: set[ir.Sym] = set()  # by name
        for s in ir.walk(stmts):
            for e in _stmt_exprs(s):
                for x in _exprs(e):
                    if isinstance(x, ir.Name):
                        _read(self.read, x.sym)
        for s in ir.walk(stmts):  # a kept SetAttr reads its namespace
            if isinstance(s, ir.SetAttr) and not self._dead(s):
                _read(self.read, s.sym)
            for e in _stmt_exprs(s):  # (one in a macro call's body: kept, see block)
                for x in _exprs(e):
                    if isinstance(x, ir.MacroCall):
                        for a in ir.walk(x.body):
                            if isinstance(a, ir.SetAttr) and a.sym is not None:
                                _read(self.read, a.sym)

    def _pure(self, e: ir.Expr) -> bool:
        """Evaluating *e* cannot fail (known from the analysis) and has no
        effect: no macro call (a set block) in it with a statement acting
        beyond its value (setting a namespace attribute, break, continue,
        one not translated)."""
        if _acts(e):
            return False
        if isinstance(e, ir.Namespace):
            return not e.bad and all(self._pure(x) for _, x in e.attrs)
        v = self.values.get(e)
        return v is not None and not v.err

    def _dead(self, s: ir.Stmt) -> bool:
        if isinstance(s, ir.SetAttr):
            ns = self.values.get(s)  # Jinja refuses an attribute of anything else
            return s.sym is not None and s.sym not in self.read and ns is not None \
                and ns.kinds == {"ns"} and not ns.err and self._pure(s.expr)
        return isinstance(s, ir.Set) and s.sym not in self.read and self._pure(s.expr)

    def block(self, stmts: list[ir.Stmt]) -> list[ir.Stmt]:
        out = []
        for s in stmts:
            if self._dead(s):
                self.removed = True
                continue
            if isinstance(s, ir.If):
                s = ir.If([(t, self.block(b)) for t, b in s.branches], self.block(s.orelse))
            elif isinstance(s, ir.For):
                s.body = self.block(s.body)
            out.append(s)
        return out


def fold(stmts: list[ir.Stmt], values: Values) -> list[ir.Stmt]:
    stmts = Folding(values).block(stmts)
    while True:  # a removed store may leave the stores to the symbols it read dead
        dead = _DeadStores(values, stmts)
        stmts = dead.block(stmts)
        if not dead.removed:
            return stmts

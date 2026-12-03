"""Constant folding and dead-code elimination over the IR, from the values
of :mod:`.analyze`.

* An expression with one known scalar value that cannot fail becomes a
  constant (its operands are not evaluated: they cannot fail either).
* ``a and b`` / ``a or b`` whose left operand decides (and cannot fail)
  become the operand Jinja returns; as a condition (only its truth value
  used: an ``if``'s test, and the ``and`` / ``or`` / ``not`` operands in
  it) ``a and b`` with *b* known true (``a or b``: false) becomes *a*.
* An ``if`` branch whose test is known false is removed; known true, it
  becomes the else and the branches after it are removed.
* A ``for`` over undefined is removed (no items), over none it becomes a
  raise (not iterable).

An expression the analysis did not reach (its value unknown) is left as
is.
"""

from __future__ import annotations

import dataclasses

from . import ir
from .domain import V
from .runtime import LITERAL_MAX


class Folding:
    def __init__(self, values: dict[ir.Expr, V]):
        self.values = values
        self.keep: set[ir.Expr] = set()  # not to be folded (see block)

    def _decided(self, e: ir.Expr) -> bool | None:
        """*e*'s truth value, if known and *e* cannot fail."""
        v = self.values.get(e)
        return None if v is None or v.err else v.truth()

    def expr(self, e: ir.Expr) -> ir.Expr:
        v = self.values.get(e)
        if v is None:
            return e
        if not v.err and v.exact() and e not in self.keep:
            c = _constant(v)
            if c is not None:
                self.values[c] = v
                return c
        if isinstance(e, (ir.And, ir.Or)):
            t = self._decided(e.left)
            if t is not None:  # the left operand decides, or the right is the value
                return self.expr(e.left if t == isinstance(e, ir.Or) else e.right)
        return self._children(e)

    def cond(self, e: ir.Expr) -> ir.Expr:
        """*e* where only its truth value is used."""
        if isinstance(e, (ir.And, ir.Or)) and self._decided(e.left) is None \
                and self._decided(e.right) == isinstance(e, ir.And):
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

    def stmt(self, s: ir.Stmt) -> list[ir.Stmt]:
        if isinstance(s, ir.Out):
            e = self.expr(s.expr)
            if isinstance(e, ir.Const) and isinstance(e.value, str):
                return [ir.Text(e.value.encode("utf-8"))]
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
            return [ir.SetAttr(s.sym, s.name, s.attr, self.expr(s.expr))]
        if isinstance(s, ir.If):
            return self._if(s)
        if isinstance(s, ir.For):
            return self._for(s)
        return [s]

    def _if(self, s: ir.If) -> list[ir.Stmt]:
        branches = []
        orelse = s.orelse
        for test, body in s.branches:
            t = self._decided(test)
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
            if v.kinds == {"undefined"}:
                return []
            if v.kinds == {"none"}:
                return [ir.Raise()]
        s.iter = self.expr(s.iter)
        s.body = self.block(s.body)
        return [s]


def _first_operand(e: ir.Expr) -> ir.Expr:
    while isinstance(e, ir.BinOp) and e.op == "add":
        e = e.left
    return e


def _constant(v: V) -> ir.Expr | None:
    if v.kinds == {"undefined"}:
        return ir.Undefined()
    if isinstance(v.value, str) and len(v.value.encode("utf-8")) > LITERAL_MAX:
        return None  # left to the C translation (it puts long text in pieces)
    return ir.Const(v.value)


def fold(stmts: list[ir.Stmt], values: dict[ir.Expr, V]) -> list[ir.Stmt]:
    return Folding(values).block(stmts)

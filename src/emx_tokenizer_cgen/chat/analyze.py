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

What the analysis does not know is :data:`~.domain.TOP`: the passes after
it leave such an expression to the C translation (which may refuse it).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import ir
from .domain import ANY, MAX_MESSAGES, TOP, UNDEFINED, V, const, interval, of
from .runtime import FIELDS

_ROUNDS = 3  # rounds of a for's fixpoint before its ints widen

# The state: per symbol its value; per (namespace symbol, attribute) the
# attribute's.  None: not reached.
Env = dict


@dataclass
class _Loop:
    breaks: list[Env] = field(default_factory=list)
    continues: list[Env] = field(default_factory=list)


class Analysis:
    def __init__(self):
        # Per reached expression its value; per reached SetAttr the value of
        # its target (a namespace, or what else the name may be).
        self.values: dict[ir.Expr | ir.SetAttr, V] = {}
        self.loops: list[_Loop] = []
        self.dead = 0  # analyzing statements that never run

    def run(self, stmts: list[ir.Stmt]) -> dict[ir.Expr, V]:
        self.block(stmts, {})
        return self.values

    # --- expressions ---------------------------------------------------

    def expr(self, e: ir.Expr, env: Env) -> V:
        method = getattr(self, f"_expr_{type(e).__name__}", None)
        v = method(e, env) if method else TOP
        old = self.values.get(e)
        self.values[e] = v if old is None else old.join(v)
        return v

    def read(self, sym: ir.Sym, env: Env) -> V:
        """*sym*'s value: set in *env*, else what it starts with."""
        if sym in env:
            return env[sym]
        if sym.outer is not None:
            return self.read(sym.outer, env)
        return self.expr(sym.initial, env)

    def _expr_Const(self, e: ir.Const, env: Env) -> V:
        return const(e.value)

    def _expr_Undefined(self, e: ir.Undefined, env: Env) -> V:
        return UNDEFINED

    def _expr_Messages(self, e: ir.Messages, env: Env) -> V:
        return of("msgs")

    def _expr_AddGenerationPrompt(self, e: ir.AddGenerationPrompt, env: Env) -> V:
        return of("bool")

    def _expr_Name(self, e: ir.Name, env: Env) -> V:
        return self.read(e.sym, env)

    def _expr_Item(self, e: ir.Item, env: Env) -> V:
        return of("msg")  # a message of the for over the messages: in range

    def _expr_LoopVar(self, e: ir.LoopVar, env: Env) -> V:
        return of("loop")

    def _expr_Getattr(self, e: ir.Getattr, env: Env) -> V:
        obj = self.expr(e.obj, env)
        return self._item(obj, e.attr, isinstance(e.obj, ir.Item), env, attr=True)

    def _expr_Getitem(self, e: ir.Getitem, env: Env) -> V:
        obj = self.expr(e.obj, env)
        key = self.expr(e.key, env) if not isinstance(e.key, ir.Slice) else None
        if obj.kinds == {"msgs"}:
            if isinstance(e.key, ir.Slice):
                err = False  # a bound other than an int or none fails
                for x in (e.key.start, e.key.stop, e.key.step):
                    if x is not None:
                        v = self.expr(x, env)
                        err = err or v.err or not v.kinds <= {"int", "none"}
                return of("msgs", err=err)
            if key.kinds == {"int"}:  # out of range: undefined
                return of("msg", "undefined", err=key.err)
        if key is not None and key.kinds == {"str"} and isinstance(key.value, str):
            return self._item(obj, key.value, isinstance(e.obj, ir.Item), env, attr=False)
        return TOP

    def _item(self, obj: V, key: str, item: bool, env: Env, attr: bool) -> V:
        """``obj.key`` / ``obj[key]``; *item*: obj is a for's message."""
        if obj.kinds == {"msg"} or obj.kinds == {"msg", "undefined"}:
            # A message out of range (undefined): its fields fail.
            err = not item or obj.err
            if key in FIELDS:  # NULL: left out
                return of("str", "undefined", err=err)
            return of("undefined", err=err)  # the C API sets no other field
        if obj.kinds == {"ns"} and obj.value is not ANY and attr:
            return env.get((obj.value, key), UNDEFINED).failing(obj.err)
        if obj.kinds == {"loop"} and attr:
            n = MAX_MESSAGES
            bounds = {"index0": (0, n - 1), "index": (1, n), "length": (1, n),
                      "revindex0": (0, n - 1), "revindex": (1, n)}
            if key in bounds:
                return interval(*bounds[key])
            if key in ("first", "last"):
                return of("bool")
        return TOP

    def _expr_BinOp(self, e: ir.BinOp, env: Env) -> V:
        a, b = self.expr(e.left, env), self.expr(e.right, env)
        err = a.err or b.err
        known = a.value is not ANY and b.value is not ANY
        if e.op in ("add", "sub") and a.kinds == b.kinds == {"int"}:
            # Python's ints: the C translation refuses what may not fit.
            if e.op == "add":
                return interval(a.lo + b.lo, a.hi + b.hi, err)
            return interval(a.lo - b.hi, a.hi - b.lo, err)
        if e.op == "add" and a.kinds <= {"str", "undefined", "none"} \
                and b.kinds <= {"str", "undefined", "none"}:
            # Of strings; any other operand fails.
            err = err or a.kinds != {"str"} or b.kinds != {"str"}
            return of("str", value=a.value + b.value if known and not err else ANY, err=err)
        return TOP

    def _expr_Neg(self, e: ir.Neg, env: Env) -> V:
        a = self.expr(e.operand, env)
        if a.kinds == {"int"}:
            return interval(-a.hi, -a.lo, a.err)
        return TOP

    def _expr_Compare(self, e: ir.Compare, env: Env) -> V:
        values = [self.expr(e.left, env)] + [self.expr(x, env) for _, x in e.ops]
        err = any(v.err for v in values) or any(
            not _comparable(op, a, b) for (op, _), a, b in zip(e.ops, values, values[1:]))
        if len(e.ops) == 1 and all(v.exact() for v in values):
            op = e.ops[0][0]
            a, b = (_py(v) for v in values)
            if op in ("eq", "ne"):
                return of("bool", value=(a == b) == (op == "eq"), err=err)
        return of("bool", err=err)

    def _expr_Not(self, e: ir.Not, env: Env) -> V:
        a = self.expr(e.operand, env)
        t = a.truth()
        return of("bool", value=ANY if t is None else not t, err=a.err)

    # Jinja's `and` / `or` give an operand; the right one is not evaluated
    # when the left decides.
    def _expr_And(self, e: ir.And, env: Env) -> V:
        a = self.expr(e.left, env)
        t = a.truth()
        if t is False and not a.err:  # (else not folded: the right is translated)
            return a
        b = self.expr(e.right, env)
        if t is True:
            return b.failing(a.err)
        # a (falsy) or b: falsy if b is.
        return a.join(b).with_truth(False if b.truth() is False else None)

    def _expr_Or(self, e: ir.Or, env: Env) -> V:
        a = self.expr(e.left, env)
        t = a.truth()
        if t is True and not a.err:  # (else not folded: the right is translated)
            return a
        b = self.expr(e.right, env)
        if t is False:
            return b.failing(a.err)
        # a (truthy) or b: truthy if b is.
        return a.join(b).with_truth(True if b.truth() is True else None)

    def _expr_CondExpr(self, e: ir.CondExpr, env: Env) -> V:
        test = self.expr(e.test, env)
        t = test.truth()
        if t is not None and not test.err:  # one branch evaluated
            return self.expr(e.then if t else e.else_, env)
        return self.expr(e.then, env).join(self.expr(e.else_, env)).failing(test.err)

    def _expr_Test(self, e: ir.Test, env: Env) -> V:
        a = self.expr(e.operand, env)
        for x in [*e.args, *e.kwargs.values()]:
            self.expr(x, env)
        if e.args or e.kwargs:  # (divisibleby 0, in of a non-container: fail)
            return of("bool", err=True)
        t = a.test(e.name)
        return of("bool", value=ANY if t is None else t, err=a.err)

    def _expr_Filter(self, e: ir.Filter, env: Env) -> V:
        a = self.expr(e.operand, env)
        for x in [*e.args, *e.kwargs.values()]:
            self.expr(x, env)
        if e.name == "length" and a.kinds == {"msgs"}:
            return interval(0, MAX_MESSAGES, a.err)
        if e.name == "tojson" and a.kinds == {"none"}:
            return of("str", value="null", err=a.err)
        return TOP

    def _expr_Namespace(self, e: ir.Namespace, env: Env) -> V:
        for _, x in e.attrs:
            self.expr(x, env)
        return TOP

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
        self.expr(s.expr, env)
        return env

    def _stmt_Raise(self, s: ir.Raise, env: Env) -> Env | None:
        return None

    def _stmt_UnsupportedStmt(self, s: ir.UnsupportedStmt, env: Env) -> Env | None:
        return env  # refused when translated

    def _stmt_Set(self, s: ir.Set, env: Env) -> Env | None:
        env = dict(env)
        if isinstance(s.expr, ir.Namespace):
            for key, x in s.expr.attrs:
                env[(s.sym, key)] = self.expr(x, env)
            self.values[s.expr] = env[s.sym] = of("ns", value=s.sym)
        else:
            env[s.sym] = self.expr(s.expr, env)
        return env

    def _stmt_SetAttr(self, s: ir.SetAttr, env: Env) -> Env | None:
        ns = self.read(s.sym, env) if s.sym is not None else TOP
        old = self.values.get(s)
        self.values[s] = ns if old is None else old.join(ns)  # what it sets in
        value = self.expr(s.expr, env)
        env = dict(env)
        if ns.kinds == {"ns"} and ns.value is not ANY:
            env[(ns.value, s.attr)] = value
        else:  # maybe any namespace: its attribute is not known any more
            for key in env:
                if isinstance(key, tuple) and key[1] == s.attr:
                    env[key] = TOP
        return env

    def _join(self, envs: list[Env | None]) -> Env | None:
        """The state after any of *envs* (None: not reached)."""
        envs = [x for x in envs if x is not None]
        if not envs:
            return None
        out = {}
        for key in set().union(*envs):
            values = [x[key] if key in x else self._start(key, x) for x in envs]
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
            t = self.expr(test, env).truth()
            if t is not False:
                outs.append(self.block(body, dict(env)))
            if t is True:  # the rest is not taken
                return self._join(outs)
        outs.append(self.block(s.orelse, dict(env)))
        return self._join(outs)

    def _stmt_For(self, s: ir.For, env: Env) -> Env | None:
        it = self.expr(s.iter, env)
        if it.kinds == {"undefined"}:  # no items
            return env
        if it.kinds == {"none"}:  # not iterable: fails
            return None
        local = set(s.locals)

        def outside(x: Env | None) -> Env | None:  # the body's symbols end with it
            return None if x is None else {k: v for k, v in x.items() if k not in local}

        head = env
        rounds = 0
        while True:
            rounds += 1
            self.loops.append(_Loop())
            body = {k: v for k, v in head.items() if k not in local}
            end = self.block(s.body, body)
            loop = self.loops.pop()
            new = self._join([head] + [outside(x) for x in [end, *loop.continues]])
            if new is not None and rounds > _ROUNDS:  # an int still growing: unbounded
                new = {k: head[k].widen(v) if k in head else v for k, v in new.items()}
            if new == head:
                return self._join([head] + [outside(x) for x in loop.breaks])
            head = new

    def _stmt_Break(self, s: ir.Break, env: Env) -> Env | None:
        if not self.dead:
            self.loops[-1].breaks.append(env)
        return None

    def _stmt_Continue(self, s: ir.Continue, env: Env) -> Env | None:
        if not self.dead:
            self.loops[-1].continues.append(env)
        return None


def _py(v: V) -> object:
    """The Python value of an exact *v* (undefined: a value of its own,
    equal only to itself, as Jinja's Undefined)."""
    return _UNDEF if v.kinds == {"undefined"} else v.value


_UNDEF = object()


def analyze(stmts: list[ir.Stmt]) -> dict[ir.Expr, V]:
    """The value of every reached expression of *stmts*."""
    return Analysis().run(stmts)


def _comparable(op: str, a: V, b: V) -> bool:
    """``a <op> b`` cannot fail (Python: == and != never; an order of ints
    or of strings; in of a string in a string, of anything in messages)."""
    if op in ("eq", "ne"):
        return True
    if op in ("lt", "lteq", "gt", "gteq"):
        return a.kinds == b.kinds and a.kinds in ({"int"}, {"str"})
    if op in ("in", "notin"):
        return b.kinds == {"msgs"} or a.kinds == b.kinds == {"str"}
    return False

"""The abstract values of the chat template's expressions: the lattice
:mod:`.analyze` computes over.

A value (:class:`V`) is the set of Jinja kinds it may have at run time,
the one value it has if known (scalars only), its truth value if known
without the value (``a and false``: falsy), and whether evaluating it may
fail (raise in Jinja: the render returns an error).  An int has an
interval: bounds of the values it may have (Python's ints, unbounded).

Kinds:

* ``undefined``, ``none``, ``bool``, ``int``, ``str``: Jinja's scalars;
  ``float``: Python's float (of the template's constants: the C
  translation takes one only known, folded);
* ``msgs``: the messages (or a slice of them); ``msg``: one message;
* ``loop``: a for's ``loop``; ``ns``: a namespace (its value: the symbol
  it is set to, whose attributes the analysis tracks);
* ``strs``: a string's ``split`` (its pieces; exact: a tuple), indexed or in a ``for``;
* ``slist``: a list of strings (none, undefined) built at render time (a
  literal, ``+``); ``list``: one of any items;
* ``json``: a value of the tools, or a dict built at render time (its kind
  known at the render only);
* ``sel``: a selection of the messages (``selectattr`` / ``rejectattr``,
  ``| list``), its items not tracked; exact ``()``: none (of a string's
  characters that lack the attribute, of none or undefined);
* ``range``: a ``range(...)`` (only iterated; its items' bounds as an
  int's interval, lo > hi: none);
* ``other``: anything else (what the translation does not know).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

KINDS = frozenset({"undefined", "none", "bool", "int", "float", "str", "msgs", "msg", "loop", "ns",
                   "strs", "slist", "list", "sel", "func", "json", "range", "other"})
SCALARS = frozenset({"undefined", "none", "bool", "int", "float", "str"})

# Most messages a conversation may have (the C API refuses more,
# chat_add): far beyond any chat, and small enough that the template's int
# arithmetic over the message count (loop.index, messages | length, a
# counter per message) mostly stays within 32 bits without checks.
MAX_MESSAGES = 2**16

# Most items of a range (jinja2.sandbox's MAX_RANGE: more, Jinja's error).
MAX_RANGE = 100000


class _Any:
    def __repr__(self) -> str:
        return "ANY"


ANY = _Any()  # the value is not known


@dataclass(frozen=True)
class V:
    kinds: frozenset[str]
    value: object = ANY  # the value, if one is known (None: Jinja's none)
    err: bool = False  # evaluating it may fail
    truthy: bool | None = None  # its truth value, if known otherwise
    lo: float = -math.inf  # an int: the least value it may have
    hi: float = math.inf  # the greatest
    # A message as a value (a dict of the fields the C API sets, not all the
    # caller's): 1 it may be one or a list of them, n > 1 hold one in n - 1
    # dicts (at most, by string keys; _MD_DEEP: or deeper).
    md: int = 0
    safe: bool = False  # it may be a Markup (safe's: see Analysis.expr)
    # It may be a generator (Jinja's items filter as a value; of kind json:
    # a value at the render, see P_jgen), not iterated (see emit).
    gen: bool = False
    # Of kind strs (a split's pieces): it may have none (a split of
    # whitespace, str.split(); a separator's always has one).
    empty: bool = False
    # A container (not a scalar) that may hold a Markup (its repr
    # Markup('...'); see Analysis.expr, _repr): n > 0 in n - 1 containers
    # in it at most.
    msafe: int = 0

    def exact(self) -> bool:
        """One known scalar value (undefined counts as one)."""
        if self.kinds == {"undefined"}:
            return True
        return self.value is not ANY and len(self.kinds) == 1 and self.kinds <= SCALARS

    def join(self, other: V) -> V:
        """Either value (control flow merges)."""
        same = self.value is other.value or (
            self.value is not ANY and other.value is not ANY and type(self.value) is
            type(other.value) and self.value == other.value
            and (not isinstance(self.value, float) or repr(self.value) == repr(other.value)))
        if self == other and same:  # (0.0 == -0.0: written apart)
            return self
        value = self.value if same else ANY
        a, b = self.truth(), other.truth()
        lo, hi = _hull(self, other)
        return V(self.kinds | other.kinds, value, self.err or other.err,
                 a if a == b else None, lo, hi, max(self.md, other.md),
                 self.safe or other.safe, self.gen or other.gen, self.empty or other.empty,
                 max(self.msafe, other.msafe))

    def widen(self, new: V) -> V:
        """The join with *new*, a bound that moved unbounded (a loop's
        fixpoint ends)."""
        v = self.join(new)
        return replace(v, lo=v.lo if v.lo >= self.lo or "int" not in self.kinds else -math.inf,
                       hi=v.hi if v.hi <= self.hi or "int" not in self.kinds else math.inf)

    def failing(self, err: bool = True) -> V:
        return replace(self, err=self.err or err)

    def with_truth(self, truthy: bool | None) -> V:
        return replace(self, truthy=truthy)

    def restrict(self, kinds: frozenset[str]) -> V:
        """*self* where it is of *kinds* (a test's outcome known)."""
        if self.kinds <= kinds:
            return self
        return replace(self, kinds=self.kinds & kinds)

    def fails(self) -> bool:
        """Evaluating it always fails (it has no value)."""
        return not self.kinds and self.err

    def truth(self) -> bool | None:
        """Jinja's truth value, if the same for every value it may have."""
        if not self.kinds:
            return None
        if self.truthy is not None:
            return self.truthy
        seen = set()
        for kind in self.kinds:
            if kind in ("undefined", "none"):
                seen.add(False)
            elif kind in ("bool", "int", "float", "str") and self.value is not ANY:
                seen.add(bool(self.value))
            else:  # not known, or a kind the translation decides at run time
                return None
        return seen.pop() if len(seen) == 1 else None

    def test(self, name: str) -> bool | None:
        """The test ``is <name>``, if the same for every value it may have."""
        if name not in TESTS or "other" in self.kinds or not self.kinds:
            return None
        if name in ("true", "false") and self.kinds == {"bool"} and self.value is not ANY:
            return bool(self.value) is (name == "true")  # (a bool known: its value)
        seen = {_test(name, kind) for kind in self.kinds}
        return seen.pop() if len(seen) == 1 else None


# The tests the analysis knows, per kind (other: either outcome; json, a
# value of the tools: defined, else either).
TESTS = {"defined": lambda k: k != "undefined", "undefined": lambda k: k == "undefined",
         "none": lambda k: k == "none", "string": lambda k: k == "str",
         "integer": lambda k: k == "int", "boolean": lambda k: k == "bool",
         "number": lambda k: k in ("int", "bool", "float"),  # (Python's: a bool an int)
         "float": lambda k: k == "float",
         # (Jinja's undefined iterates as empty, a loop over itself)
         "iterable": lambda k: k in ("str", "undefined", "msgs", "msg", "loop", "strs", "sel",
                                     "slist", "list", "range"),
         # (Jinja's: len() and __getitem__; a loop, a select: not)
         "sequence": lambda k: k in ("str", "undefined", "msgs", "msg", "strs", "slist", "list",
                                     "range"),
         "mapping": lambda k: k == "msg",  # (a namespace, loop: not)
         # (Python's identity: only a bool may be True, False)
         "true": lambda k: None if k == "bool" else False,
         "false": lambda k: None if k == "bool" else False}


def _test(name: str, kind: str) -> bool | None:
    if kind == "json" and name not in ("defined", "undefined"):
        return None
    if kind == "sel" and name == "sequence":  # (a generator not, its | list a list)
        return None
    return TESTS[name](kind)


def passing(name: str, outcome: bool) -> frozenset[str]:
    """The kinds of the values whose test *name* has *outcome*."""
    return frozenset(k for k in KINDS if k == "other" or _test(name, k) in (None, outcome))


def _hull(a: V, b: V) -> tuple[float, float]:
    """The interval of either int (of an int and a value of no int: its)."""
    if "int" not in a.kinds:
        return b.lo, b.hi
    if "int" not in b.kinds:
        return a.lo, a.hi
    return min(a.lo, b.lo), max(a.hi, b.hi)


def of(*kinds: str, value: object = ANY, err: bool = False) -> V:
    assert set(kinds) <= KINDS
    return V(frozenset(kinds), value, err)


def interval(lo: float, hi: float, err: bool = False) -> V:
    """An int in [lo, hi]."""
    if lo == hi:
        return V(frozenset({"int"}), int(lo), err, None, lo, hi)
    return V(frozenset({"int"}), ANY, err, None, lo, hi)


def const(value: object) -> V:
    """A known scalar (str, int, float, bool or None)."""
    if value is None:
        return of("none", value=None)
    if isinstance(value, bool):
        return of("bool", value=value)
    if isinstance(value, int):
        return interval(value, value)
    if isinstance(value, float):
        return of("float", value=value)
    return of("str", value=value)


UNDEFINED = of("undefined")
TOP = V(KINDS, ANY, True)  # anything; may fail
FAILS = V(frozenset(), ANY, True)  # no value: evaluating it always fails

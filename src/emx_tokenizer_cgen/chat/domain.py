"""The abstract values of the chat template's expressions: the lattice
:mod:`.analyze` computes over.

A value (:class:`V`) is the set of Jinja kinds it may have at run time,
the one value it has if known (scalars only), its truth value if known
without the value (``a and false``: falsy), and whether evaluating it may
fail (raise in Jinja: the render returns an error).

Kinds:

* ``undefined``, ``none``, ``bool``, ``int``, ``str``: Jinja's scalars;
* ``msgs``: the messages (or a slice of them); ``msg``: one message;
* ``loop``: a for's ``loop``; ``ns``: a namespace (its value: the symbol
  it is set to, whose attributes the analysis tracks);
* ``other``: anything else (what the translation does not know).
"""

from __future__ import annotations

from dataclasses import dataclass

KINDS = frozenset({"undefined", "none", "bool", "int", "str", "msgs", "msg", "loop", "ns",
                   "other"})
SCALARS = frozenset({"undefined", "none", "bool", "int", "str"})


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

    def exact(self) -> bool:
        """One known scalar value (undefined counts as one)."""
        if self.kinds == {"undefined"}:
            return True
        return self.value is not ANY and len(self.kinds) == 1 and self.kinds <= SCALARS

    def join(self, other: V) -> V:
        """Either value (control flow merges)."""
        if self == other:
            return self
        value = self.value if self.value is other.value or (
            self.value is not ANY and other.value is not ANY and type(self.value) is
            type(other.value) and self.value == other.value) else ANY
        a, b = self.truth(), other.truth()
        return V(self.kinds | other.kinds, value, self.err or other.err,
                 a if a == b else None)

    def failing(self, err: bool = True) -> V:
        return V(self.kinds, self.value, self.err or err, self.truthy)

    def with_truth(self, truthy: bool | None) -> V:
        return V(self.kinds, self.value, self.err, truthy)

    def truth(self) -> bool | None:
        """Jinja's truth value, if the same for every value it may have."""
        if self.truthy is not None:
            return self.truthy
        seen = set()
        for kind in self.kinds:
            if kind in ("undefined", "none"):
                seen.add(False)
            elif kind in ("bool", "int", "str") and self.value is not ANY:
                seen.add(bool(self.value))
            else:  # not known, or a kind the translation decides at run time
                return None
        return seen.pop() if len(seen) == 1 else None

    def test(self, name: str) -> bool | None:
        """The test ``is <name>``, if the same for every value it may have."""
        tests = {"defined": lambda k: k != "undefined", "undefined": lambda k: k == "undefined",
                 "none": lambda k: k == "none", "string": lambda k: k == "str"}
        if name not in tests or "other" in self.kinds:
            return None
        seen = {tests[name](kind) for kind in self.kinds}
        return seen.pop() if len(seen) == 1 else None


def of(*kinds: str, value: object = ANY, err: bool = False) -> V:
    assert set(kinds) <= KINDS
    return V(frozenset(kinds), value, err)


def const(value: object) -> V:
    """A known scalar (str, int, bool or None)."""
    if value is None:
        return of("none", value=None)
    if isinstance(value, bool):
        return of("bool", value=value)
    return of("int" if isinstance(value, int) else "str", value=value)


UNDEFINED = of("undefined")
TOP = V(KINDS, ANY, True)  # anything; may fail

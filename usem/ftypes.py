"""Types, and the compiled (first-order) types of Hepple's decomposition.

Types
    e, t                       atoms (any identifier is an atom)
    A -> B                     functions, right associative

Compiled types (Section 6.2 of doc/usem.tex)
    A compiled type is a list of slots and an atomic result. A slot is an
    atom B, possibly annotated with the hypotheses it requires, B<h1,h2>:
    the argument filling it must contain those hypotheses (scope), and they
    are abstracted over when it is consumed. A word X : (A -> B) -> C keeps
    the residual B<h> -> C, and a hypothesis h : A goes to the store.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True)
class Atom:
    name: str

    def __str__(self):
        return self.name


@dataclass(frozen=True)
class Arrow:
    arg: "Type"
    res: "Type"

    def __str__(self):
        a = f"({self.arg})" if isinstance(self.arg, Arrow) else str(self.arg)
        return f"{a} -> {self.res}"


Type = Union[Atom, Arrow]


def args_and_result(t: Type) -> tuple[list[Type], Atom]:
    """A1 -> ... -> An -> R  gives  ([A1, ..., An], R)."""
    args = []
    while isinstance(t, Arrow):
        args.append(t.arg)
        t = t.res
    return args, t


class TypeSyntaxError(ValueError):
    pass


_TOKEN = re.compile(r"\s*(?:(->)|([()])|([A-Za-z][A-Za-z0-9_']*))")


def parse_type(src: str) -> Type:
    toks, pos, src = [], 0, src.strip()
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m or m.end() == pos:
            raise TypeSyntaxError(f"bad type {src!r} at {src[pos:]!r}")
        toks.append(m.group(m.lastindex))
        pos = m.end()
    toks.append(None)
    i = 0

    def arrow():
        nonlocal i
        left = atom()
        if toks[i] == "->":
            i += 1
            return Arrow(left, arrow())
        return left

    def atom():
        nonlocal i
        tok = toks[i]
        if tok == "(":
            i += 1
            t = arrow()
            if toks[i] != ")":
                raise TypeSyntaxError(f"missing ')' in {src!r}")
            i += 1
            return t
        if tok is None or tok in ("->", ")"):
            raise TypeSyntaxError(f"bad type {src!r}")
        i += 1
        return Atom(tok)

    t = arrow()
    if toks[i] is not None:
        raise TypeSyntaxError(f"bad type {src!r}: unexpected {toks[i]!r}")
    return t


@dataclass(frozen=True)
class Slot:
    """A slot of a compiled type: an atom and the hypotheses it requires."""
    atom: Atom
    alpha: tuple = ()          # hypothesis ids, e.g. ("h1",), in abstraction order

    def __str__(self):
        return f"{self.atom}<{','.join(self.alpha)}>" if self.alpha else str(self.atom)


@dataclass(frozen=True)
class CType:
    """A compiled type: slots, filled left to right, and an atomic result."""
    slots: tuple               # (Slot, ...)
    result: Atom

    @property
    def is_atom(self) -> bool:
        return not self.slots

    def rest(self) -> "CType":
        return CType(self.slots[1:], self.result)

    def __str__(self):
        return " -> ".join([str(s) for s in self.slots] + [str(self.result)])


def atomic(name: str) -> CType:
    return CType((), Atom(name))


def compile_type(t: Type, new_hypothesis) -> CType:
    """Hepple's compilation of t. Each argument A1 -> ... -> Ak -> B that is
    not an atom becomes the slot B<h1..hk>; `new_hypothesis(Ai, j)` is
    called for each Ai (j is the slot) and returns the id of a fresh
    hypothesis, which the caller compiles in turn (so deeper types give
    hypotheses of hypotheses)."""
    args, result = args_and_result(t)
    slots = []
    for j, a in enumerate(args):
        inner, b = args_and_result(a)
        alpha = tuple(new_hypothesis(c, j) for c in inner)
        slots.append(Slot(b, alpha))
    return CType(tuple(slots), result)

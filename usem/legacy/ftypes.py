"""Types with labelled atoms, and Hepple's first-order compilation.

Types
    t, e, e_s, t_n, ...        atoms; the part after '_' is a label
    A -> B                     functions (right associative)

Labels stand in for word order: with no order to tell the subject from
the object, `reads : e_o -> e_s -> t`, `john : e_s`, `mary : e_o` say who
does what. An atom's base type (its name up to '_') is what the meaning
has: e_s and e_o are both entities.

Compiled ("first-order") types, Hepple 1996
    every argument is an atom, possibly carrying a set α of hypothesis
    indices it must be built from:  B⟨α⟩ -> C. A higher-order argument
    A -> B of a word X : (A -> B) -> C is excised: it becomes a
    hypothesis {i} : A : x_i, and X keeps the residual B⟨{i}⟩ -> C,
    which, applied to u : B, gives X (λx_i. u).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union


# ---------------------------------------------------------------- types

@dataclass(frozen=True)
class Atom:
    name: str

    @property
    def base(self) -> str:
        return self.name.split("_", 1)[0]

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


def unlabel(t: Type) -> Type:
    """The type with labels removed: e_o -> e_s -> t  becomes  e -> e -> t."""
    if isinstance(t, Atom):
        return Atom(t.base)
    return Arrow(unlabel(t.arg), unlabel(t.res))


def args_and_result(t: Type) -> tuple[list[Type], Atom]:
    """A1 -> ... -> An -> R  gives  ([A1, ..., An], R)."""
    args = []
    while isinstance(t, Arrow):
        args.append(t.arg)
        t = t.res
    return args, t


_TOKEN = re.compile(r"\s*(?:(->)|([()])|([A-Za-z][A-Za-z0-9_']*))")


class TypeSyntaxError(ValueError):
    pass


def parse_type(src: str) -> Type:
    toks, pos = [], 0
    src = src.strip()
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


# ---------------------------------------------------------------- compiled types

@dataclass(frozen=True)
class CArg:
    """An argument of a compiled type: an atom, and the hypotheses
    (index, variable), in order, that the argument must contain and that
    are abstracted over when it is consumed."""
    atom: Atom
    hyps: tuple = ()          # ((index, var), ...)

    @property
    def alpha(self) -> frozenset:
        return frozenset(i for i, _ in self.hyps)

    def __str__(self):
        if not self.hyps:
            return str(self.atom)
        return f"{self.atom}<{','.join(str(i) for i, _ in self.hyps)}>"


@dataclass(frozen=True)
class CType:
    """A compiled type: arguments (consumed left to right) and an atomic result."""
    args: tuple               # (CArg, ...)
    result: Atom

    @property
    def is_atom(self) -> bool:
        return not self.args

    def rest(self) -> "CType":
        return CType(self.args[1:], self.result)

    def __str__(self):
        return " -> ".join([str(a) for a in self.args] + [str(self.result)])


@dataclass(frozen=True)
class Hypothesis:
    index: int
    var: str
    type: CType


class Counter:
    """Fresh hypothesis indices and variables."""
    def __init__(self, start: int):
        self.next = start

    def fresh(self) -> tuple[int, str]:
        i = self.next
        self.next += 1
        return i, f"h{i}"


def compile_type(t: Type, counter: Counter) -> tuple[CType, list[Hypothesis]]:
    """Hepple's compilation. Each argument A1 -> ... -> Am -> B of t that is
    not an atom becomes the residual argument B⟨i1..im⟩, and each Aj a
    hypothesis {ij} : Aj : h_ij, itself compiled (so deeper types give
    hypotheses of hypotheses)."""
    args, result = args_and_result(t)
    cargs, hyps = [], []
    for a in args:
        inner, b = args_and_result(a)
        excised = []
        for c in inner:
            index, var = counter.fresh()
            ctype, more = compile_type(c, counter)
            hyps.append(Hypothesis(index, var, ctype))
            hyps.extend(more)
            excised.append((index, var))
        cargs.append(CArg(b, tuple(excised)))
    return CType(tuple(cargs), result), hyps

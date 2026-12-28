"""Run-time values produced by the evaluator."""
from __future__ import annotations
from dataclasses import dataclass

from typing import Callable

from .syntax import Term, Lam, SetLit
from .env import Env


class Value:
    pass


@dataclass(frozen=True)
class IntVal(Value):
    value: int

    def __str__(self): return str(self.value)


@dataclass(frozen=True)
class BoolVal(Value):
    value: bool

    def __str__(self): return "true" if self.value else "false"


@dataclass(frozen=True)
class EntVal(Value):
    """An individual of the domain. Two entities are equal iff they have
    the same name."""
    name: str

    def __str__(self): return f'"{self.name}"'


class FunVal(Value):
    """Anything that can be applied: closures, relations, built-ins.
    Functions cannot be compared with ==."""


@dataclass(frozen=True, eq=False)
class Closure(FunVal):
    """A lambda together with the environment it was defined in.

    This is the heart of the environment model: instead of substituting
    the argument into the body, we remember where free variables live.
    """
    param: str
    body: Term
    env: Env

    def __str__(self): return f"<closure {Lam(self.param, self.body)}>"


@dataclass(frozen=True, eq=False)
class Relation(FunVal):
    """The characteristic function of a set of n-tuples of entities.

    Applied to an entity a, a relation of arity 1 returns whether (a,) is in
    the set; a relation of arity n > 1 returns the relation of arity n - 1
    made of the tuples that start with a (curried application).
    """
    tuples: frozenset
    arity: int

    def __str__(self): return f"<relation {SetLit(self.tuples, self.arity)}>"


@dataclass(frozen=True, eq=False)
class Builtin(FunVal):
    """A primitive function such as `and`, applied one argument at a time."""
    name: str
    arity: int
    fn: Callable
    args: tuple = ()

    def __str__(self): return f"<builtin {self.name}>"

"""Environment-based, call-by-value evaluator (big-step semantics).

    env |- x        => env(x)
    env |- (lambda (x) e) => <x, e, env>                (closure)
    env |- e1 e2    => v   if  env |- e1 => <x, e, env'>
                               env |- e2 => v2
                               env'[x := v2] |- e => v
"""
from __future__ import annotations

from typing import Optional

from .syntax import (Term, Var, Lam, App, IntLit, BoolLit, EntLit, SetLit, If, Let,
                     Prim, Program, Word, CategoryType)
from .lexicon import Lexicon, Entry, LEXICON_NAME
from .values import Value, IntVal, BoolVal, EntVal, FunVal, Closure, Relation, Builtin
from .env import Env, EMPTY


class EvalError(Exception):
    """A run-time error. The type checker (step 2) will rule these out."""


def evaluate(term: Term, env: Env = EMPTY) -> Value:
    if isinstance(term, Var):
        return env.lookup(term.name)

    if isinstance(term, Lam):
        return Closure(term.param, term.body, env)

    if isinstance(term, App):
        return apply(evaluate(term.fun, env), evaluate(term.arg, env))

    if isinstance(term, IntLit):
        return IntVal(term.value)

    if isinstance(term, BoolLit):
        return BoolVal(term.value)

    if isinstance(term, EntLit):
        return EntVal(term.name)

    if isinstance(term, SetLit):
        return Relation(term.tuples, term.arity)

    if isinstance(term, If):
        cond = evaluate(term.cond, env)
        if not isinstance(cond, BoolVal):
            raise EvalError(f"condition is not a boolean: {cond}")
        return evaluate(term.then if cond.value else term.else_, env)

    if isinstance(term, Let):
        value = evaluate(term.value, env)
        return evaluate(term.body, env.extend(term.name, value))

    if isinstance(term, Prim):
        return _prim(term.op, evaluate(term.left, env), evaluate(term.right, env))

    raise EvalError(f"unknown term {term!r}")


def apply(fun: Value, arg: Value) -> Value:
    if isinstance(fun, Closure):
        return evaluate(fun.body, fun.env.extend(fun.param, arg))

    if isinstance(fun, Relation):
        if not isinstance(arg, EntVal):
            raise EvalError(f"a relation applies to entities, not {arg}")
        if fun.arity == 1:
            return BoolVal((arg.name,) in fun.tuples)
        rest = frozenset(t[1:] for t in fun.tuples if t[0] == arg.name)
        return Relation(rest, fun.arity - 1)

    if isinstance(fun, Builtin):
        args = fun.args + (arg,)
        if len(args) < fun.arity:
            return Builtin(fun.name, fun.arity, fun.fn, args)
        return fun.fn(*args)

    raise EvalError(f"cannot apply non-function {fun}")


def execute(program: Program, env: Optional[Env] = None) -> tuple[Optional[Value], Env]:
    """Run a program. Each `define x = e` evaluates e and extends the
    environment with x, like a `let` whose body is the rest of the program.
    Returns the value of the final term (None if there is none) and the
    environment, so the REPL can keep definitions from one line to the next.
    By default a program starts in a fresh prelude (the built-ins).

    The entities mentioned in the program are added to the model's domain
    first, so exists and forall range over them.
    """
    if env is None:
        env = make_prelude()
    model = env.lookup(MODEL_NAME)
    model.entities |= entities_in(program)
    for d in program.defs:
        if isinstance(d, CategoryType):
            continue                      # only matters to the type checker
        if isinstance(d, Word):
            env.lookup(LEXICON_NAME).add(Entry(d.word, d.category, d.value, evaluate(d.value, env)))
        else:
            env = env.extend(d.name, evaluate(d.value, env))
    value = evaluate(program.body, env) if program.body is not None else None
    return value, env


_ARITH = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
_COMPARE = {"<": lambda a, b: a < b}


def _prim(op: str, left: Value, right: Value) -> Value:
    if op == "==":
        if type(left) is not type(right) or isinstance(left, FunVal):
            raise EvalError(f"cannot compare {left} and {right}")
        return BoolVal(left == right)
    if not (isinstance(left, IntVal) and isinstance(right, IntVal)):
        raise EvalError(f"'{op}' expects integers, got {left} and {right}")
    if op in _ARITH:
        return IntVal(_ARITH[op](left.value, right.value))
    if op in _COMPARE:
        return BoolVal(_COMPARE[op](left.value, right.value))
    raise EvalError(f"unknown primitive {op}")


# ---------------------------------------------------------------- prelude
# Built-ins, bound in the initial environment. They are ordinary curried
# functions, so they can be passed around:  twice not true

class Model:
    """The domain of entities that the quantifiers range over: every entity
    constant that has appeared in the program (or REPL session) so far."""

    def __init__(self, entities=()):
        self.entities: set[str] = set(entities)


MODEL_NAME = "%model"     # not a valid identifier, so programs cannot see it


def entities_in(node) -> set[str]:
    """All entity names occurring in a term, definition or program."""
    if isinstance(node, EntLit):
        return {node.name}
    if isinstance(node, SetLit):
        return {name for tup in node.tuples for name in tup}
    found = set()
    for value in getattr(node, "__dict__", {}).values():
        for child in (value if isinstance(value, tuple) else (value,)):
            if hasattr(child, "__dict__"):
                found |= entities_in(child)
    return found


def _bool(name, v):
    if not isinstance(v, BoolVal):
        raise EvalError(f"'{name}' expects booleans, got {v}")
    return v.value


def _quantifier(name: str, model: Model, combine) -> Builtin:
    """exists / forall: apply the predicate to every entity of the domain."""
    def fn(pred):
        results = (_bool(name, apply(pred, EntVal(e))) for e in sorted(model.entities))
        return BoolVal(combine(results))
    return Builtin(name, 1, fn)


def _iota(model: Model) -> Builtin:
    """iota P: the unique entity of the domain that satisfies P, as in
    "the student". If no entity or several entities satisfy P, the
    description has no referent (its presupposition fails): an error."""
    def fn(pred):
        found = [e for e in sorted(model.entities) if _bool("iota", apply(pred, EntVal(e)))]
        if len(found) != 1:
            which = "no entity" if not found else "several entities (" + ", ".join(f'"{e}"' for e in found) + ")"
            raise EvalError(f"iota: {which} satisfy the predicate, so the description has no referent")
        return EntVal(found[0])
    return Builtin("iota", 1, fn)


def make_prelude(model: Model | None = None) -> Env:
    """A fresh initial environment, whose quantifiers range over `model`."""
    model = Model() if model is None else model
    return (EMPTY
        .extend(MODEL_NAME, model)
        .extend(LEXICON_NAME, Lexicon())
        .extend("and", Builtin("and", 2, lambda a, b: BoolVal(_bool("and", a) and _bool("and", b))))
        .extend("or",  Builtin("or",  2, lambda a, b: BoolVal(_bool("or", a) or _bool("or", b))))
        .extend("not", Builtin("not", 1, lambda a: BoolVal(not _bool("not", a))))
        .extend("implies", Builtin("implies", 2,
                                   lambda a, b: BoolVal(not _bool("implies", a) or _bool("implies", b))))
        .extend("exists", _quantifier("exists", model, any))
        .extend("forall", _quantifier("forall", model, all))
        .extend("iota", _iota(model)))


PRELUDE = make_prelude()   # for evaluate(); programs get a fresh one from execute()

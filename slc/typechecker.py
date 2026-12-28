"""The type checker: the simply typed lambda calculus, with no inference.

Types:  T ::= Int | Bool (t) | Entity (e) | T -> T

Every lambda parameter must carry a type annotation; a lambda without one
is rejected. Everything else gets its type from its parts.

Rules (Γ maps variables to types):

    Γ ⊢ x : Γ(x)
    Γ ⊢ 123 : Int        Γ ⊢ true : Bool        Γ ⊢ "john" : Entity
    Γ ⊢ {(a1,…,an), …} : Entity -> … -> Entity -> Bool      (n Entity's)

    Γ, x:T1 ⊢ e : T2
    ──────────────────────────────── (lambda)
    Γ ⊢ (lambda (x:T1) e) : T1 -> T2

    Γ ⊢ f : T1 -> T2    Γ ⊢ a : T1
    ────────────────────────────── (application)
    Γ ⊢ f a : T2

    Γ ⊢ c : Bool   Γ ⊢ a : T   Γ ⊢ b : T          Γ ⊢ e1 : T1   Γ, x:T1 ⊢ e2 : T2
    ───────────────────────────────── (if)      ─────────────────────────────── (let)
    Γ ⊢ if c then a else b : T                   Γ ⊢ let x = e1 in e2 : T2

    + - * : Int, Int -> Int     < : Int, Int -> Bool
    == : T, T -> Bool   where T is Int, Bool or Entity (functions cannot be compared)

    Built-ins:  and, or, implies : Bool -> Bool -> Bool     not : Bool -> Bool
                exists, forall : (Entity -> Bool) -> Bool
                iota : (Entity -> Bool) -> Entity

    define x = e : checked like a let whose body is the rest of the program.
    word w : C = e : e is type-checked; the word is not a variable of the program.
                     If every atom of C has a declared type, e must have the type
                     C stands for.
    category A : T : declares that atom A stands for type T (optional).
"""
from __future__ import annotations

from typing import Optional

from .syntax import (Term, Var, Lam, App, IntLit, BoolLit, EntLit, SetLit, If, Let,
                     Prim, Program, Type, TInt, TBool, TEntity, TArrow,
                     Category, CAtom, CSlash, Word, CategoryType)


class TypeCheckError(Exception):
    pass


INT, BOOL, ENTITY = TInt(), TBool(), TEntity()


def arrow(*types: Type) -> Type:
    """arrow(A, B, C) = A -> B -> C"""
    result = types[-1]
    for t in reversed(types[:-1]):
        result = TArrow(t, result)
    return result


# Γ at the start of every program: the built-in connectives.
PRELUDE_TYPES = {
    "and": arrow(BOOL, BOOL, BOOL),
    "or":  arrow(BOOL, BOOL, BOOL),
    "not": arrow(BOOL, BOOL),
    "implies": arrow(BOOL, BOOL, BOOL),
    "exists": arrow(arrow(ENTITY, BOOL), BOOL),
    "forall": arrow(arrow(ENTITY, BOOL), BOOL),
    "iota": arrow(arrow(ENTITY, BOOL), ENTITY),
}


# Categories have no built-in meaning. A program may declare the type of an
# atomic category with  category N : e -> t ; the declarations are kept in Γ
# under CATEGORIES (not a valid identifier, so no program can refer to it).
# A functor X/Y or X\Y then has type type(Y) -> type(X).
CATEGORIES = "%categories"


def category_type(cat: Category, declared: dict) -> Optional[Type]:
    """The type a category stands for, or None if one of its atoms has no
    declared type (then the word is not checked)."""
    if isinstance(cat, CAtom):
        return declared.get(cat.name)
    if isinstance(cat, CSlash):
        arg, res = category_type(cat.arg, declared), category_type(cat.result, declared)
        return TArrow(arg, res) if arg is not None and res is not None else None
    return None


def check_word(word: Word, env: dict) -> Type:
    t = typeof(word.value, env)
    if word.category is not None:
        expected = category_type(word.category, env.get(CATEGORIES, {}))
        if expected is not None and expected != t:
            raise TypeCheckError(f"the category {word.category} of '{word.word}' stands for "
                                 f"type {expected} (from your category declarations), "
                                 f"but its meaning has type {t}")
    return t


def typeof(term: Term, env: dict) -> Type:
    """Γ ⊢ term : T  — returns T, or raises TypeCheckError."""
    if isinstance(term, Var):
        if term.name not in env:
            raise TypeCheckError(f"unbound variable {term.name}")
        t = env[term.name]
        if t is None:
            raise TypeCheckError(f"{term.name} was defined in untyped mode and has no type")
        return t

    if isinstance(term, IntLit):
        return INT
    if isinstance(term, BoolLit):
        return BOOL
    if isinstance(term, EntLit):
        return ENTITY
    if isinstance(term, SetLit):
        return arrow(*([ENTITY] * term.arity), BOOL)

    if isinstance(term, Lam):
        if term.param_type is None:
            raise TypeCheckError(f"parameter {term.param} has no type annotation "
                                 f"in {_short(term)} (write {term.param}:T)")
        body = typeof(term.body, {**env, term.param: term.param_type})
        return TArrow(term.param_type, body)

    if isinstance(term, App):
        fun = typeof(term.fun, env)
        arg = typeof(term.arg, env)
        if not isinstance(fun, TArrow):
            raise TypeCheckError(f"{_short(term.fun)} has type {fun}, "
                                 f"it is not a function and cannot be applied")
        if fun.arg != arg:
            raise TypeCheckError(f"{_short(term.fun)} expects an argument of type {fun.arg}, "
                                 f"but {_short(term.arg)} has type {arg}")
        return fun.res

    if isinstance(term, If):
        cond = typeof(term.cond, env)
        if cond != BOOL:
            raise TypeCheckError(f"the condition {_short(term.cond)} has type {cond}, not Bool")
        then, else_ = typeof(term.then, env), typeof(term.else_, env)
        if then != else_:
            raise TypeCheckError(f"the branches of if have different types: {then} and {else_}")
        return then

    if isinstance(term, Let):
        value = typeof(term.value, env)
        return typeof(term.body, {**env, term.name: value})

    if isinstance(term, Prim):
        left, right = typeof(term.left, env), typeof(term.right, env)
        if term.op == "==":
            if left != right:
                raise TypeCheckError(f"cannot compare {_short(term.left)} : {left} "
                                     f"with {_short(term.right)} : {right}")
            if isinstance(left, TArrow):
                raise TypeCheckError(f"cannot compare functions: {_short(term)}")
            return BOOL
        for side, t in ((term.left, left), (term.right, right)):
            if t != INT:
                raise TypeCheckError(f"'{term.op}' expects Int operands, "
                                     f"but {_short(side)} has type {t}")
        return BOOL if term.op == "<" else INT

    raise TypeCheckError(f"unknown term {term!r}")


def _short(term: Term, limit: int = 40) -> str:
    s = str(term)
    return s if len(s) <= limit else s[:limit - 1] + "…"


# ---------------------------------------------------------------- API

def check(term: Term, env: Optional[dict] = None) -> Type:
    """The type of a term in Γ (by default, the prelude)."""
    return typeof(term, PRELUDE_TYPES if env is None else env)


def check_program(program: Program, env: Optional[dict] = None):
    """Check definitions then the final term.

    Returns (type of the final term or None, list of (declaration, type),
    new Γ). The REPL passes Γ back in for the next input.
    """
    env = dict(PRELUDE_TYPES if env is None else env)
    defs = []
    for d in program.defs:
        if isinstance(d, CategoryType):
            env[CATEGORIES] = {**env.get(CATEGORIES, {}), d.name: d.type}
            defs.append((d, d.type))
        elif isinstance(d, Word):
            defs.append((d, check_word(d, env)))
        else:
            t = typeof(d.value, env)
            env[d.name] = t
            defs.append((d, t))
    body = typeof(program.body, env) if program.body is not None else None
    return body, defs, env

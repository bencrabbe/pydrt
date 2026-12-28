"""Symbolic normalization: β-reduction of terms to normal form.

Unlike the evaluator, which computes values (closures, sets, truth values),
the normalizer rewrites a term into another term:

    ((lambda (x) body) arg)   →β   body[x := arg]
    let x = e in body          →    body[x := e]

and keeps going, also under lambdas, until no redex is left. Free names
(sleeps, forall, "john", …) are left alone: they are the constants of the
logical form. In the simply typed calculus every term has a normal form
(strong normalization); untyped terms such as ((lambda (x) x x) (lambda (x) x x))
may not, so a step limit stops the reduction.

Reduction is in normal order (leftmost-outermost redex first), which finds
the normal form whenever one exists.
"""
from __future__ import annotations

import itertools

from .syntax import Term, Var, Lam, App, If, Let, Prim


class NormalizationError(Exception):
    pass


MAX_STEPS = 10_000


# ---------------------------------------------------------------- free variables

def free_vars(term: Term) -> set[str]:
    if isinstance(term, Var):
        return {term.name}
    if isinstance(term, Lam):
        return free_vars(term.body) - {term.param}
    if isinstance(term, App):
        return free_vars(term.fun) | free_vars(term.arg)
    if isinstance(term, Let):
        return free_vars(term.value) | (free_vars(term.body) - {term.name})
    if isinstance(term, If):
        return free_vars(term.cond) | free_vars(term.then) | free_vars(term.else_)
    if isinstance(term, Prim):
        return free_vars(term.left) | free_vars(term.right)
    return set()                       # literals, entities, sets


def fresh(name: str, avoid: set[str]) -> str:
    """name', name'', … : the first variant of name not in avoid."""
    base = name.rstrip("'")
    for n in itertools.count(1):
        candidate = base + "'" * n
        if candidate not in avoid:
            return candidate


# ---------------------------------------------------------------- substitution

def subst(term: Term, x: str, s: Term) -> Term:
    """term[x := s], renaming bound variables to avoid capturing the free
    variables of s:  (lambda (y) x)[x := y]  =  (lambda (y') y)."""
    if isinstance(term, Var):
        return s if term.name == x else term
    if isinstance(term, App):
        return App(subst(term.fun, x, s), subst(term.arg, x, s))
    if isinstance(term, If):
        return If(subst(term.cond, x, s), subst(term.then, x, s), subst(term.else_, x, s))
    if isinstance(term, Prim):
        return Prim(term.op, subst(term.left, x, s), subst(term.right, x, s))
    if isinstance(term, Lam):
        param, body = _avoid_capture(term.param, term.body, x, s)
        if param == x:
            return term                # x is bound here: nothing to replace
        return Lam(param, subst(body, x, s), term.param_type)
    if isinstance(term, Let):
        value = subst(term.value, x, s)
        name, body = _avoid_capture(term.name, term.body, x, s)
        if name == x:
            return Let(name, value, body)
        return Let(name, value, subst(body, x, s))
    return term


def _avoid_capture(y: str, body: Term, x: str, s: Term):
    """Rename binder y in body if substituting s for x would capture it."""
    if y != x and y in free_vars(s) and x in free_vars(body):
        z = fresh(y, free_vars(s) | free_vars(body) | {x})
        return z, subst(body, y, Var(z))
    return y, body


# ---------------------------------------------------------------- reduction

def normalize(term: Term, max_steps: int = MAX_STEPS) -> Term:
    """The β-normal form of term (also expanding let)."""
    budget = [max_steps]

    def step():
        budget[0] -= 1
        if budget[0] < 0:
            raise NormalizationError(f"no normal form found after {max_steps} steps "
                                     f"(the term may not terminate)")

    def whnf(t: Term) -> Term:
        """Reduce the head until it is not a redex (weak head normal form)."""
        while True:
            if isinstance(t, Let):
                step()
                t = subst(t.body, t.name, t.value)
            elif isinstance(t, App):
                fun = whnf(t.fun)
                if isinstance(fun, Lam):
                    step()
                    t = subst(fun.body, fun.param, t.arg)
                else:
                    return App(fun, t.arg)
            else:
                return t

    def nf(t: Term) -> Term:
        t = whnf(t)
        if isinstance(t, Lam):
            return Lam(t.param, nf(t.body), t.param_type)
        if isinstance(t, App):
            return App(nf(t.fun), nf(t.arg))
        if isinstance(t, If):
            return If(nf(t.cond), nf(t.then), nf(t.else_))
        if isinstance(t, Prim):
            return Prim(t.op, nf(t.left), nf(t.right))
        return t

    return nf(term)

"""Print slc terms in the usual logical notation, for reading.

    forall (lambda (x1) implies (student x1) (sleeps x1))
    ∀x1.(student(x1) → sleeps(x1))

Quantifiers and ι bind one variable: ∀x. ∃x. ιx. A quantifier's body is in
parentheses when it is a binary connective, so a quantified formula is always
closed on the right and never needs parentheses of its own. The connectives
are infix (∧ ∨ →) or prefix (¬); they bind ¬ > ∧ > ∨ > →, and → associates to
the right. A predicate applied to its arguments is written P(a, b). Entity
constants lose their quotes, and x == y is written x = y. Anything else (a
partial application, if, let, arithmetic) falls back to slc's own syntax.
"""
from __future__ import annotations

from slc.syntax import App, EntLit, Lam, Prim, Term, Var

BINDERS = {"forall": "∀", "exists": "∃", "iota": "ι"}
BINARY = {"implies": ("→", 1), "or": ("∨", 2), "and": ("∧", 3)}
EQ, NOT, ATOM = 3.5, 4, 5      # = binds tighter than ∧, looser than ¬


def spine(t: Term) -> tuple[Term, list[Term]]:
    """f a1 ... an  ->  (f, [a1, ..., an])"""
    args = []
    while isinstance(t, App):
        args.append(t.arg)
        t = t.fun
    return t, args[::-1]


def show_logic(t: Term) -> str:
    return _show(t)[0]


def _wrap(t: Term, level: int) -> str:
    """t, in parentheses if it binds less tightly than `level`."""
    s, lv = _show(t)
    return s if lv >= level else f"({s})"


def _show(t: Term) -> tuple[str, int]:
    """The string and its precedence level."""
    if isinstance(t, EntLit):
        return t.name, ATOM
    if isinstance(t, Lam):
        return f"λ{t.param}.{_body(t.body)}", ATOM
    if isinstance(t, Prim) and t.op == "==":
        return f"{_wrap(t.left, ATOM)} = {_wrap(t.right, ATOM)}", EQ
    f, args = spine(t)
    name = f.name if isinstance(f, Var) else None
    if name in BINDERS and len(args) == 1 and isinstance(args[0], Lam):
        lam = args[0]
        return f"{BINDERS[name]}{lam.param}.{_body(lam.body)}", ATOM
    if name == "not" and len(args) == 1:
        return "¬" + _wrap(args[0], NOT), NOT
    if name in BINARY and len(args) == 2:
        op, lv = BINARY[name]
        # ∧ and ∨ are associative; → associates to the right
        left = _wrap(args[0], lv + 1 if name == "implies" else lv)
        return f"{left} {op} {_wrap(args[1], lv)}", lv
    if args and isinstance(f, Var):
        return f"{f.name}({', '.join(_show(a)[0] for a in args)})", ATOM
    if args:
        return f"({_show(f)[0]})({', '.join(_show(a)[0] for a in args)})", ATOM
    s = str(t)
    return (s, ATOM) if isinstance(t, Var) or " " not in s else (f"({s})", ATOM)


def _body(t: Term) -> str:
    s, lv = _show(t)
    return s if lv >= NOT else f"({s})"

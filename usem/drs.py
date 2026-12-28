"""Discourse representation structures (Section 8 of doc/usem.tex).

DRSs are slc terms of type d, built from six constants. Discourse referents
are λ-bound, so β-normalization renames them and merged boxes never clash:

    cond φ                    t -> d                  [ | φ ]
    merge K K'                d -> d -> d             K ⊕ K'
    new (λx. K)               (e -> d) -> d           [x | ] ⊕ K
    imp (λx. K) (λx. K')      (e -> d) -> (e -> d) -> d
                                                      [ | [x | ] ⊕ K ⇒ K' ]
    neg K                     d -> d                  [ | ¬K ]
    pre (λx. K) (λx. K')      (e -> d) -> (e -> d) -> d
                                                      K', presupposing [x | ] ⊕ K

`to_box` reads a closed normal term off as a Box, and moves the presupposed
boxes to where they are bound or accommodated; `to_fol` translates a Box
to first-order logic (an slc term the evaluator can run); `is_true` checks a
Box in the model directly, much faster; `show_box` and `show_linear` print it.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

from slc.env import Env
from slc.evaluator import MODEL_NAME, EvalError, evaluate
from slc.normalize import free_vars, subst
from slc.syntax import App, BoolLit, Lam, Term, Var
from slc.values import BoolVal, EntVal

from .logic import show_logic, spine

CONSTANTS = ("cond", "merge", "new", "imp", "neg", "pre")
UNUSED = "?none"            # a metavariable without antecedent: its condition is dropped


class DRSError(Exception):
    pass


# ---------------------------------------------------------------- boxes

@dataclass(frozen=True)
class Box:
    refs: tuple[str, ...] = ()
    conds: tuple = ()

    def __add__(self, other: Box) -> Box:            # merge
        return Box(self.refs + other.refs, self.conds + other.conds)

    def referents(self) -> set[str]:
        """Every referent declared in the box, at any depth."""
        out = set(self.refs)
        for c in self.conds:
            out |= c.referents()
        return out

    def rename(self, m: dict) -> Box:
        return Box(tuple(m.get(x, x) for x in self.refs), tuple(c.rename(m) for c in self.conds))


@dataclass(frozen=True)
class Pred:
    """An atomic condition: a term of type t, such as read x1 x2."""
    term: Term

    def referents(self): return set()

    def rename(self, m):
        # simultaneous: through temporary names, so x1 -> x2, x2 -> x3 works
        t = self.term
        tmp = {x: f"%{i}" for i, x in enumerate(m)}
        for x, y in tmp.items():
            t = subst(t, x, Var(y))
        for x, y in tmp.items():
            t = subst(t, y, Var(m[x]))
        return Pred(t)


@dataclass(frozen=True)
class Neg:
    box: Box

    def referents(self): return self.box.referents()
    def rename(self, m): return Neg(self.box.rename(m))


@dataclass(frozen=True)
class Imp:
    ante: Box
    cons: Box

    def referents(self): return self.ante.referents() | self.cons.referents()
    def rename(self, m): return Imp(self.ante.rename(m), self.cons.rename(m))


# ---------------------------------------------------------------- readout

def base(name: str) -> str:
    """A DRS constant may be tagged with the node it comes from, as new@3
    (see discourse.py); this strips the tag."""
    return name.split("@", 1)[0]


def is_drs(term: Term) -> bool:
    """Does the term look like a DRS term (a DRS constant at its head)?"""
    f, _ = spine(term)
    return isinstance(f, Var) and base(f.name) in CONSTANTS


class _Open:
    """A box under construction. Its conditions are Preds, holders
    [kind, box, ...] for the complex conditions, and slots ["slot"], which
    mark where a presupposition arose."""

    def __init__(self, refs=()):
        self.refs, self.conds = list(refs), []
        self.first = (0, 0)     # how many referents and conditions were put first

    def free(self, metas: dict) -> set[str]:
        """The variables used in the box and not declared in it; assigned
        metavariables count as their antecedent."""
        out = set()
        for c in self.conds:
            if isinstance(c, Pred):
                for v in free_vars(c.term):
                    out |= free_vars(metas[v]) if v in metas else {v}
            elif c[0] == "imp":
                out |= c[1].free(metas) | (c[2].free(metas) - set(c[1].refs))
            elif c[0] == "neg":
                out |= c[1].free(metas)
        return out - set(self.refs)

    def close(self) -> Box:
        conds = []
        for c in self.conds:
            if isinstance(c, Pred):
                conds.append(c)
            elif c[0] == "neg":
                conds.append(Neg(c[1].close()))
            elif c[0] == "imp":
                conds.append(Imp(c[1].close(), c[2].close()))
        return Box(tuple(self.refs), tuple(conds))


def to_box(term: Term, taken: set[str] = frozenset(), origins: dict | None = None,
           antecedents=None) -> Box:
    """Read a closed β-normal term of type d off as a box. Referents are
    named x1, x2, ... in reading order, avoiding the names in `taken` and the
    free variables of the term. If the binders are tagged (new@3), `origins`
    receives, for each node, the first referent its binders introduce.

    The boxes presupposed by `pre` are then moved to where they land (see
    `_land`). `antecedents`, called once `origins` is filled, gives the
    antecedents known at this point, as a dict from metavariables to terms."""
    avoid = set(taken) | free_vars(term)
    names, referents = (f"x{i}" for i in itertools.count(1)), set()
    presupposed = []                        # (box, path), innermost first

    def fresh(tag: str) -> str:
        x = next(n for n in names if n not in avoid)
        avoid.add(x)
        referents.add(x)
        if tag and origins is not None:
            origins.setdefault(tag, x)
        return x

    def open_(t: Term, x: str) -> Term:
        """The body of the abstraction t, with its variable replaced by x
        (t is η-expanded if it is not an abstraction)."""
        if isinstance(t, Lam):
            return subst(t.body, t.param, Var(x))
        return App(t, Var(x))

    # A path lists the boxes accessible from a position, outermost first, each
    # with its condition that leads to the position (None: after them all).
    def below(path, cond, *boxes):
        path[-1][0].conds.append(cond)
        return path[:-1] + [(path[-1][0], cond)] + [(b, None) for b in boxes]

    def go(t: Term, path: list):
        f, args = spine(t)
        name, _, tag = f.name.partition("@") if isinstance(f, Var) else ("", "", "")
        box = path[-1][0]
        if name == "cond" and len(args) == 1:
            if UNUSED not in free_vars(args[0]):
                box.conds.append(Pred(args[0]))
        elif name == "merge" and len(args) == 2:
            go(args[0], path)
            go(args[1], path)
        elif name == "new" and len(args) == 1:
            x = fresh(tag)
            box.refs.append(x)
            go(open_(args[0], x), path)
        elif name == "imp" and len(args) == 2:
            x = fresh(tag)
            ante, cons = _Open([x]), _Open()
            inside = below(path, ["imp", ante, cons], ante)
            go(open_(args[0], x), inside)
            go(open_(args[1], x), inside + [(cons, None)])
        elif name == "neg" and len(args) == 1:
            k = _Open()
            go(args[0], below(path, ["neg", k], k))
        elif name == "pre" and len(args) == 2:
            x = fresh(tag)
            k = _Open([x])
            inside = below(path, ["slot"], k)
            go(open_(args[0], x), inside)
            presupposed.append((k, inside[:-1]))
            go(open_(args[1], x), path)
        else:
            raise DRSError(f"not a DRS term: {t}")

    top = _Open()
    go(term, [(top, None)])
    if presupposed:
        _land(presupposed, antecedents() if antecedents else {}, referents)
    return top.close()


def _land(presupposed: list, metas: dict, referents: set[str]):
    """Merge each presupposed box into the outermost box from which all its
    free referents are accessible, its antecedent included (Section 8.6).
    This binds it in the box of its antecedent, or accommodates it. A box
    waits for the ones inside it, and for the ones that declare a referent it
    needs. What needs nothing is listed first. If no box will do, it stays in place, and resolution reports the
    antecedent that is not accessible."""
    waiting = list(presupposed)
    while waiting:
        def ready(p):
            k, path = p
            on_path = [b for b, _ in path]
            need = k.free(metas)
            return not any(q is not k and (any(b is k for b, _ in qpath)
                                           or (need & set(q.refs)
                                               and not any(b is q for b in on_path)))
                           for q, qpath in waiting)
        k, path = next((p for p in waiting if ready(p)), waiting[0])
        waiting = [p for p in waiting if p[0] is not k]
        need, seen = k.free(metas) & referents, set()
        for box, cond in path:
            seen |= set(box.refs)
            if need <= seen:
                break
        if need:
            at = next((i for i, c in enumerate(box.conds) if c is cond), len(box.conds))
            box.conds[at:at] = k.conds
            box.refs += k.refs
        else:
            (r, c), box.first = box.first, (box.first[0] + len(k.refs), box.first[1] + len(k.conds))
            box.refs[r:r], box.conds[c:c] = k.refs, k.conds


def numbering(box: Box) -> dict[str, str]:
    """A renaming of the referents to x1, x2, ... in display order."""
    out = {}

    def go(b: Box):
        for x in b.refs:
            out[x] = f"x{len(out) + 1}"
        for c in b.conds:
            if isinstance(c, Neg):
                go(c.box)
            elif isinstance(c, Imp):
                go(c.ante)
                go(c.cons)
    go(box)
    return out


def canonical(box: Box) -> str:
    """The box written so that boxes equal up to the names of referents and
    the order of conditions get the same string. (Boxes with symmetric
    referents may be missed; different boxes never collide.)"""
    def write(b: Box) -> str:
        conds = sorted(show_logic(c.term) if isinstance(c, Pred)
                       else "¬" + write(c.box) if isinstance(c, Neg)
                       else write(c.ante) + "⇒" + write(c.cons) for c in b.conds)
        return "[" + " ".join(sorted(b.refs)) + "|" + ",".join(conds) + "]"

    refs = sorted(box.referents(), key=lambda x: (len(x), x))
    colour = dict.fromkeys(refs, 0)
    for _ in range(3):                      # refine by the conditions they occur in
        view = {x: write(box.rename({y: "o" if y == x else f"c{colour[y]}" for y in refs}))
                for x in refs}
        ranks = {v: i for i, v in enumerate(sorted(set(view.values())))}
        colour = {x: ranks[view[x]] for x in refs}
    order = sorted(refs, key=lambda x: colour[x])
    return write(box.rename({x: f"y{i}" for i, x in enumerate(order, 1)}))


# ---------------------------------------------------------------- truth conditions

def to_fol(box: Box) -> Term:
    """The standard translation:
        [x̄ | C1 ... Cn]*     = ∃x̄ (C1* ∧ ... ∧ Cn*)
        ([x̄ | C̄] ⇒ K)*      = ∀x̄ (C̄* → K*)
        (¬K)*                = ¬K*"""
    return _quantify("exists", box.refs, _conj(box.conds))


def _conj(conds) -> Term:
    if not conds:
        return BoolLit(True)
    out = _cond(conds[-1])
    for c in reversed(conds[:-1]):
        out = App(App(Var("and"), _cond(c)), out)
    return out


def _cond(c) -> Term:
    if isinstance(c, Pred):
        return c.term
    if isinstance(c, Neg):
        return App(Var("not"), to_fol(c.box))
    ante = App(App(Var("implies"), _conj(c.ante.conds)), to_fol(c.cons))
    return _quantify("forall", c.ante.refs, ante)


def _quantify(q: str, refs, body: Term) -> Term:
    for x in reversed(refs):
        body = App(Var(q), Lam(x, body))
    return body


def is_true(box: Box, env: Env) -> bool:
    """Is there an embedding of the box in the model of `env`? The same truth
    conditions as evaluating `to_fol(box)`, but each condition is checked as
    soon as its referents have a value, and not once all the referents have."""
    entities = [EntVal(e) for e in sorted(env.lookup(MODEL_NAME).entities)]
    names = {}                                  # id of a condition -> its free names

    def free(c) -> set[str]:
        if id(c) not in names:
            if isinstance(c, Pred):
                out = free_vars(c.term)
            elif isinstance(c, Neg):
                out = free_box(c.box)
            else:
                out = (free_box(c.ante) | (free_box(c.cons) - set(c.ante.refs)))
            names[id(c)] = out
        return names[id(c)]

    def free_box(b: Box) -> set[str]:
        return set().union(*map(free, b.conds)) - set(b.refs)

    def embeddings(refs: frozenset, conds: list, env: Env):
        """The extensions of env to refs that satisfy the conditions."""
        waiting = []
        for c in conds:
            if free(c) & refs:
                waiting.append(c)
            elif not holds(c, env):
                return
        if not refs:
            yield env
            return
        # next, the referent that the most conditions can be checked on
        x = max(sorted(refs), key=lambda r: sum(free(c) & refs == {r} for c in waiting))
        for e in entities:
            yield from embeddings(refs - {x}, waiting, env.extend(x, e))

    def embeddable(b: Box, env: Env) -> bool:
        return any(True for _ in embeddings(frozenset(b.refs), b.conds, env))

    def holds(c, env: Env) -> bool:
        if isinstance(c, Neg):
            return not embeddable(c.box, env)
        if isinstance(c, Imp):
            return all(embeddable(c.cons, g)
                       for g in embeddings(frozenset(c.ante.refs), c.ante.conds, env))
        v = evaluate(c.term, env)
        if not isinstance(v, BoolVal):
            raise EvalError(f"a condition must be true or false, not {v}")
        return v.value

    for name in sorted(free_box(box)):
        env.lookup(name)                        # unknown constants are always reported
    return embeddable(box, env)


# ---------------------------------------------------------------- display

def show_linear(box: Box) -> str:
    """[x1 x2 | book(x2), read(x1, x2)]"""
    refs = " ".join(box.refs) + " " if box.refs else " "
    conds = " " + ", ".join(_show_cond_linear(c) for c in box.conds) if box.conds else " "
    return f"[{refs}|{conds}]"


def _show_cond_linear(c) -> str:
    if isinstance(c, Pred):
        return show_logic(c.term)
    if isinstance(c, Neg):
        return "¬" + show_linear(c.box)
    return f"{show_linear(c.ante)} ⇒ {show_linear(c.cons)}"


def show_box(box: Box) -> list[str]:
    """The box drawn with box-drawing characters, as a list of lines."""
    rows = []                                    # lines of the condition part
    for c in box.conds:
        rows += _draw_cond(c)
    head = " ".join(box.refs)
    width = max([len(head)] + [len(r) for r in rows] + [1])
    line = lambda s: "│ " + s.ljust(width) + " │"
    out = ["┌" + "─" * (width + 2) + "┐", line(head), "├" + "─" * (width + 2) + "┤"]
    out += [line(r) for r in rows] or [line("")]
    out.append("└" + "─" * (width + 2) + "┘")
    return out


def _draw_cond(c) -> list[str]:
    if isinstance(c, Pred):
        return [show_logic(c.term)]
    if isinstance(c, Neg):
        return _beside(["¬"], show_box(c.box))
    return _beside(show_box(c.ante), ["⇒"], show_box(c.cons))


def _beside(*blocks: list[str]) -> list[str]:
    """Blocks of lines side by side, one space apart, centred vertically."""
    h = max(len(b) for b in blocks)
    padded = []
    for b in blocks:
        w = max(len(s) for s in b)
        top = (h - len(b)) // 2
        padded.append([" " * w] * top + [s.ljust(w) for s in b] + [" " * w] * (h - len(b) - top))
    return [" ".join(parts) for parts in zip(*padded)]

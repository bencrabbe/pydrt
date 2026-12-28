"""Discourse units, merge and anaphora resolution (Section 8.6 of doc/usem.tex).

The parser reads one unit (a sentence) at a time. A unit has a label π_n and
the box of one reading. Referring expressions (pronouns, definites, names,
demonstratives, possessives) are coindexed with their antecedent by a token
feature:

    it[coref=1.4]           the antecedent is node 4 of unit π1
    it[coref=.4]            node 4 of the same unit
    the[coref=1.4] donkey

They all presuppose a referent, with the constant pre. The referent is
equated with a metavariable, written `coref` in the lexicon. A pronoun
presupposes nothing else; a definite adds its description:

    entry it[accom=no] : (e -> d) -> d = (lambda (Q) pre (lambda (x) cond (x == coref)) Q)
    entry the : (e -> d) -> (e -> d) -> d =
        (lambda (P Q) pre (lambda (x) merge (cond (x == coref)) (P x)) Q)

At readout each `coref` becomes a fresh metavariable ?p1, ?p2, ..., and the
binders new, imp and pre of node i are tagged new@i, imp@i, pre@i, so that
every referent knows the node it comes from. Resolution assigns a
metavariable the referent of the antecedent node, if it is accessible (DRT
accessibility): at once for an antecedent in the same unit, by merge
otherwise. The presupposed box lands next to the antecedent (drs.to_box). A
unit with unassigned metavariables is open and is not evaluated.

Without the feature coref, the equation is dropped and the presupposed box is
accommodated, unless the entry has the feature accom=no: it then needs an
antecedent (so does an entry that uses coref without pre).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from slc.normalize import free_vars, normalize, subst
from slc.syntax import Term, Var

from .drs import UNUSED, Box, DRSError, Imp, Neg, Pred, numbering, show_linear, to_box

META = "coref"                      # the metavariable, as written in entries
BINDERS = ("new", "imp", "pre")


class ResolutionError(DRSError):
    pass


@dataclass
class Unit:
    label: str                      # "1", "2", ... ("ctx" for the context)
    box: Box
    targets: dict = field(default_factory=dict)    # (unit, node) -> Term
    pending: dict = field(default_factory=dict)    # ?p -> (unit, node)
    labels: frozenset = frozenset()                # the units it contains
    source: str = ""
    metas: tuple = ()                              # the metavariables it introduced

    @property
    def is_open(self) -> bool:
        return bool(self.pending)

    def show_pending(self) -> str:
        return ", ".join(f"{m} → π{u}.{n}" for m, (u, n) in self.pending.items())


def parse_coref(value: str, label: str) -> tuple[str, str]:
    """'1.4' gives ('1', '4'); '.4' gives (label, '4')."""
    unit, dot, node = value.partition(".")
    if not dot or not node.isdigit() or (unit and not unit.isdigit()):
        raise DRSError(f"bad antecedent {value!r}: write coref=UNIT.NODE (coref=1.4) "
                       "or coref=.NODE for the same unit")
    return (unit or label), node


def read_unit(reading, label: str, metas=None, source: str = "") -> Unit:
    """The unit of a reading, with its anaphora inside the unit resolved.
    `metas` yields fresh metavariable names (?p1, ?p2, ... by default).
    Raises DRSError if the reading is not a DRS, ResolutionError if an
    antecedent in the unit is not accessible."""
    metas = metas or (f"?p{i}" for i in itertools.count(1))
    node = {n.id: n for n in reading.nodes}
    pending, bearer = {}, {}

    def meaning(n):
        t, coref, free = n.term, n.features.get("coref"), free_vars(n.term)
        if META in free:
            if coref is not None:
                m = next(metas)
                pending[m], bearer[m] = parse_coref(coref, label), n
            elif "pre" in free and n.features.get("accom") != "no":
                m = UNUSED
            else:
                raise DRSError(f"{n} has no antecedent: write "
                               f"{n.label}[coref=UNIT.NODE] or {n.label}[coref=.NODE]")
            t = subst(t, META, Var(m))
        elif coref is not None:
            raise DRSError(f"{n} does not take an antecedent: coref goes on a pronoun, a name "
                           "or the determiner of a definite")
        for b in BINDERS:
            t = subst(t, b, Var(f"{b}@{n.id}"))
        return t

    # in word order, so that metavariables are numbered alike in all readings
    words = {n.id: meaning(n) for n in reading.nodes if n.kind == "word"}
    term = normalize(reading.derivation.term(node, lambda n: words.get(n.id, n.term)))
    origins, targets = {}, {}

    def antecedents():
        targets.update(_targets(reading, label, origins))
        for m, t in pending.items():
            n = bearer[m]
            if t[0] == label and targets.get(t) == Var(origins.get(n.id, "")):
                # in this reading only: the antecedent's head may be another word in others
                raise ResolutionError(f"{n} is its own antecedent (coref={n.features['coref']})")
        return {m: targets[t] for m, t in pending.items() if t in targets}

    box = to_box(term, origins=origins, antecedents=antecedents)
    if not targets:
        antecedents()
    unit = Unit(label, box, targets, pending, frozenset([label]), source, tuple(pending))
    return _renumber(resolve(unit, frozenset([label])))


def _renumber(unit: Unit) -> Unit:
    """The unit with its referents numbered in display order."""
    ren = numbering(unit.box)
    unit.box = unit.box.rename(ren)
    unit.targets = {k: Var(ren.get(v.name, v.name)) if isinstance(v, Var) else v
                    for k, v in unit.targets.items()}
    return unit


def _targets(reading, label, origins) -> dict:
    """What each word node denotes as an antecedent: the first referent its
    binders introduce; a name's constant; otherwise (a noun, an adjective)
    the target of its head in the reading."""
    targets = {(label, nid): Var(x) for nid, x in origins.items()}
    words = [n for n in reading.nodes if n.kind == "word"]
    for n in words:
        if (label, n.id) not in targets and n.entry is not None and str(n.entry.type) == "e":
            targets[(label, n.id)] = n.term
    head = {d: h for h, _, d, _ in reading.arcs}
    for n in words:
        h, seen = n.id, set()
        while (label, h) not in targets and h in head and h not in seen:
            seen.add(h)
            h = head[h]
        if (label, h) in targets:
            targets[(label, n.id)] = targets[(label, h)]
    return targets


def resolve(unit: Unit, into: frozenset) -> Unit:
    """Assign the metavariables whose antecedent is in one of the units
    `into` (which `unit` contains)."""
    assign = {}
    for m, (u, n) in unit.pending.items():
        if u not in into:
            continue
        if (u, n) not in unit.targets:
            raise ResolutionError(f"{m}: node {n} of π{u} is not a word that "
                                  "introduces a referent or names an entity")
        assign[m] = unit.targets[(u, n)]
    if not assign:
        return unit
    box = _assign(unit.box, assign, set(), unit.box)
    pending = {m: t for m, t in unit.pending.items() if m not in assign}
    return Unit(unit.label, box, unit.targets, pending, unit.labels, unit.source, unit.metas)


def _assign(box: Box, assign: dict, acc: set, top: Box) -> Box:
    """Substitute the metavariables, checking that each referent assigned is
    accessible from the condition where its metavariable occurs."""
    acc = acc | set(box.refs)
    referents = top.referents()
    conds = []
    for c in box.conds:
        if isinstance(c, Pred):
            t = c.term
            for m, v in assign.items():
                if m not in free_vars(t):
                    continue
                if isinstance(v, Var) and v.name in referents and v.name not in acc:
                    raise ResolutionError(f"{m} := {v.name} is not possible: {v.name} is not "
                                          f"accessible, it is declared in {_blocker(top, v.name)}")
                t = subst(t, m, v)
            conds.append(Pred(t))
        elif isinstance(c, Neg):
            conds.append(Neg(_assign(c.box, assign, acc, top)))
        else:
            ante = _assign(c.ante, assign, acc, top)
            cons = _assign(c.cons, assign, acc | set(c.ante.refs), top)
            conds.append(Imp(ante, cons))
    return Box(box.refs, tuple(conds))


def _blocker(box: Box, x: str) -> str:
    """Where x is declared: the innermost negation or implication around it."""
    for c in box.conds:
        if isinstance(c, Neg) and x in c.box.referents():
            return _blocker(c.box, x) if x not in c.box.refs else f"the negation ¬{show_linear(c.box)}"
        if isinstance(c, Imp):
            for part, name in ((c.ante, "antecedent"), (c.cons, "consequent")):
                if x in part.refs:
                    return (f"the {name} of the implication "
                            f"{show_linear(c.ante)} ⇒ {show_linear(c.cons)}")
                if x in part.referents():
                    return _blocker(part, x)
    return "the box"


def merge(first: Unit, second: Unit, label: str, source: str = "") -> Unit:
    """first ⊕ second, as a new unit: the referents of `second` are renamed
    apart, then its metavariables pointing into `first` are assigned. Neither
    unit changes."""
    taken = first.box.referents() | _free(first.box)
    clash = sorted(second.box.referents() & taken, key=_order)
    names = (f"x{i}" for i in itertools.count(1))
    avoid = taken | second.box.referents()
    ren = {}
    for x in clash:
        y = next(n for n in names if n not in avoid)
        avoid.add(y)
        ren[x] = y
    box2 = second.box.rename(ren)
    targets2 = {k: (Var(ren.get(v.name, v.name)) if isinstance(v, Var) else v)
                for k, v in second.targets.items()}
    unit = Unit(label, first.box + box2, {**first.targets, **targets2},
                {**first.pending, **second.pending}, first.labels | second.labels,
                source or f"π{first.label} ⊕ π{second.label}")
    # only the second unit's metavariables may point into the first
    keep = {m: t for m, t in unit.pending.items() if m in first.pending}
    unit.pending = {m: t for m, t in unit.pending.items() if m not in first.pending}
    out = resolve(unit, first.labels)
    out.pending = {**keep, **out.pending}
    return _renumber(out)


def _free(box: Box) -> set:
    out = set()
    for c in box.conds:
        if isinstance(c, Pred):
            out |= free_vars(c.term)
        elif isinstance(c, Neg):
            out |= _free(c.box)
        else:
            out |= _free(c.ante) | _free(c.cons)
    return out


def _order(x: str):
    return (len(x), x)

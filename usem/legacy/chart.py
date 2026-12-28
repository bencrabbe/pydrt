"""An order-free chart parser over typed λ-terms (Hepple 1996).

Items are (index set, compiled type, term). Word i starts as
({i}, type, meaning); its compiled type may bring hypotheses ({j}, A, h_j).
There is one rule:

    φ : B⟨α⟩ -> C : f      ψ : B : u      φ ∩ ψ = ∅,  α ⊆ ψ
    ------------------------------------------------------
                φ ∪ ψ : C : f (λh_α. u)

It is CKY with index sets in place of spans: "adjacent" becomes
"disjoint", which is linearity (each word and hypothesis used once) and
lets anything combine with anything regardless of order. With no
higher-order types, α is always empty and this is plain function
application on sets (stage 1). The condition α ⊆ ψ makes sure a
hypothesis is abstracted over only by the word that introduced it, and
only once it has been used (stage 2).

The chart is packed: an item is a pair (index set, type), with a list of
ways of building it; terms are only spelled out for the goal items.
Goal: the set of all indices (words and their hypotheses) with the
axiom, an atom (t by default).
"""
from __future__ import annotations

import itertools
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from slc.syntax import Term, Var, Lam, App
from slc.normalize import normalize

from .ftypes import Atom, CType, Counter, compile_type, parse_type
from .lexicon import Fragment, Entry


class NoParse(Exception):
    pass


def tokenize(sentence: str) -> list[str]:
    return re.findall(r"[\w'-]+", sentence.lower())


@dataclass(frozen=True)
class Leaf:
    term: Term
    label: str                 # the word, or the hypothesis variable


@dataclass(frozen=True)
class Step:
    fun: tuple                 # the keys of the two items combined
    arg: tuple
    vars: tuple                # the hypothesis variables abstracted over


@dataclass
class Reading:
    term: Term                 # as derived, before normalization
    derivation: str
    normal: Term = field(init=False)

    def __post_init__(self):
        self.normal = normalize(self.term)

    def __str__(self):
        return str(self.normal)


class Chart:
    """The chart for one choice of lexical entries."""

    def __init__(self, entries: list[Entry]):
        self.items: dict[tuple, list] = {}     # (indices, ctype) -> [Leaf | Step]
        self.done: list[tuple] = []
        self.agenda: deque = deque()
        self.hypotheses = []
        counter = Counter(len(entries))
        for i, entry in enumerate(entries):
            ctype, hyps = compile_type(entry.type, counter)
            self.add((frozenset([i]), ctype), Leaf(entry.term, entry.word))
            for h in hyps:
                self.hypotheses.append(h)
                self.add((frozenset([h.index]), h.type), Leaf(Var(h.var), h.var))
        self.all = frozenset(range(counter.next))

    def add(self, key, how):
        if key in self.items:
            self.items[key].append(how)
        else:
            self.items[key] = [how]
            self.agenda.append(key)

    def run(self):
        while self.agenda:
            key = self.agenda.popleft()
            for other in self.done:
                self.combine(key, other)
                self.combine(other, key)
            self.done.append(key)

    def combine(self, fun, arg):
        (phi, f), (psi, a) = fun, arg
        if f.is_atom or not a.is_atom:
            return
        first = f.args[0]
        if first.atom != a.result or phi & psi or not first.alpha <= psi:
            return
        self.add((phi | psi, f.rest()), Step(fun, arg, tuple(v for _, v in first.hyps)))

    def goal(self, axiom: Atom) -> Optional[tuple]:
        key = (self.all, CType((), axiom))
        return key if key in self.items else None

    def spell(self, key, memo=None) -> list[tuple[Term, str]]:
        """All (term, derivation) pairs for a packed item."""
        memo = {} if memo is None else memo
        if key in memo:
            return memo[key]
        out = []
        for how in self.items[key]:
            if isinstance(how, Leaf):
                out.append((how.term, how.label))
                continue
            for (f, fd), (u, ud) in itertools.product(self.spell(how.fun, memo),
                                                      self.spell(how.arg, memo)):
                for v in reversed(how.vars):
                    u = Lam(v, u)
                binder = "".join(f"λ{v}." for v in how.vars)
                out.append((App(f, u), f"[{fd} {binder}{ud}]"))
        memo[key] = out
        return out

    def complete(self) -> list[tuple]:
        """What spans the whole input, whatever its type (for error messages)."""
        return [k for k in self.items if k[0] == self.all]


def parse(sentence: str, fragment: Fragment, axiom="t") -> list[Reading]:
    """The readings of the sentence: one per distinct β-normal form. The
    order of the words does not matter."""
    axiom = parse_type(axiom) if isinstance(axiom, str) else axiom
    if not isinstance(axiom, Atom):
        raise ValueError(f"the axiom must be an atom, not {axiom}")
    words = tokenize(sentence)
    if not words:
        raise NoParse("nothing to parse")
    unknown = sorted({w for w in words if not fragment.lookup(w)})
    if unknown:
        raise NoParse("not in the lexicon: " + ", ".join(unknown))

    readings, seen, spans = [], set(), set()
    for entries in itertools.product(*(fragment.lookup(w) for w in words)):
        chart = Chart(list(entries))
        chart.run()
        spans |= {str(t) for _, t in chart.complete()}
        key = chart.goal(axiom)
        if key is None:
            continue
        for term, derivation in chart.spell(key):
            r = Reading(term, derivation)
            if str(r.normal) not in seen:
                seen.add(str(r.normal))
                readings.append(r)
    if not readings:
        if spans:
            raise NoParse(f"no reading of type {axiom}; using every word once gives only "
                          + ", ".join(sorted(spans)))
        raise NoParse("no way to use every word exactly once")
    return readings

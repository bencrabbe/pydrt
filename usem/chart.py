"""The chart, the packed forest, and reading extraction (Section 7 of doc/usem.tex).

An item is a triple (head, index set, compiled type). Two rules:

    lexical       w : A_i  /  (i, {i}, A_i)
    application   (r, φ, B<α> -> C)   (r', ψ, B)  /  (r, φ ∪ ψ, C)
                  if φ ∩ ψ = ∅ (linearity) and α ⊆ ψ (scope)

Each application is a hyperedge χ -> f · a of the forest; it carries the arc
r -j-> r' and its score. Readings are read off the forest top-down: all of
them (`count` gives their number), or the k best (`kbest`, exact because the
heads are in the items). The forest is complete: this is the exhaustive search
of `:chart`, and the reference for the A* search of search.py, which only
builds what the best readings need. Terms are built on the derivation tree:
term(χ) = term(f) (λx_α. term(a)), then β-normalized; bound variables are
renamed x1, x2, ... for display.
"""
from __future__ import annotations

import heapq
import itertools
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple, Optional

from slc.normalize import free_vars, normalize
from slc.syntax import App, If, Lam, Let, Prim, Term, Var

from .ftypes import Atom, CType
from .lexicon import Lexicon, Token
from .nodes import Node, build_nodes
from .scoring import Scorer


class Item(NamedTuple):
    head: str
    idx: frozenset
    ctype: CType


@dataclass(frozen=True)
class Edge:
    """χ -> f · a, with the arc head -slot-> dep and its score; or, when
    `fun` is None, the lexical hyperedge χ -> w of node `head`."""
    result: Item
    fun: Optional[Item] = None
    arg: Optional[Item] = None
    slot: int = 0
    score: float = 0.0

    @property
    def lexical(self) -> bool:
        return self.fun is None


class NoParse(Exception):
    pass


@dataclass
class Forest:
    nodes: list
    items: dict = field(default_factory=dict)     # Item -> [Edge], in creation order
    goals: list = field(default_factory=list)

    @property
    def node(self) -> dict:
        return {n.id: n for n in self.nodes}

    def number(self) -> dict:
        """Item -> its number in the tables: initial items get their node's
        id, derived items n+m+1, n+m+2, ... in creation order."""
        names, k = {}, sum(1 for n in self.nodes if n.kind == "word")
        for it in self.items:
            if len(it.idx) == 1 and self.items[it][0].lexical:
                names[it] = it.head
            else:
                k += 1
                names[it] = str(k)
        return names


def _hopeless(nodes: list[Node]):
    """A test for items that no reading contains. The hypotheses of two slots
    of the same word must end up in two different arguments of this word, so
    no item can contain both before the word has taken its arguments."""
    slots = {n.id: [frozenset(s.alpha) for s in n.ctype.slots if s.alpha] for n in nodes}
    slots = {i: alphas for i, alphas in slots.items() if len(alphas) > 1}

    def test(item: Item) -> bool:
        for s in item.ctype.slots:
            if not item.idx.isdisjoint(s.alpha):
                return True
        for i, alphas in slots.items():
            if i not in item.idx and sum(not item.idx.isdisjoint(a) for a in alphas) > 1:
                return True
        return False
    return test


class TooLarge(Exception):
    pass


def build_forest(nodes: list[Node], scorer: Scorer, axiom: Atom, prune: bool = False,
                 limit: Optional[int] = None) -> Forest:
    """The agenda algorithm (Algorithm 1): the complete forest. With `prune`,
    the items that cannot be part of a reading are left out; the readings are
    the same. Raises TooLarge beyond `limit` items."""
    by_id = {n.id: n for n in nodes}
    lex_arity = {n.id: len(n.ctype.slots) for n in nodes}
    forest = Forest(nodes)
    scorer.prepare(nodes)
    arcs = {}                                      # (head, slot, dep) -> score
    agenda = deque()
    hopeless, dead = _hopeless(nodes), set()
    # the chart, indexed: functor items by the atom B that their next slot
    # takes and the first hypothesis that it requires, if any; atomic items by
    # their type B, alone and with each hypothesis that they contain
    arguments, functors = defaultdict(list), defaultdict(list)
    hyps = frozenset(n.id for n in nodes if n.kind == "hyp")
    turn = {}                                      # item -> when it left the agenda

    def push(edge: Edge):
        edges = forest.items.setdefault(edge.result, [])
        if not edges:
            if limit is not None and len(forest.items) > limit:
                raise TooLarge
            agenda.append(edge.result)
        edges.append(edge)

    def combine(f: Item, a: Item):
        slot = f.ctype.slots[0]
        if not f.idx.isdisjoint(a.idx) or not a.idx.issuperset(slot.alpha):
            return
        result = Item(f.head, f.idx | a.idx, f.ctype.rest())
        if prune and result not in forest.items:
            if result in dead:
                return
            if hopeless(result):
                dead.add(result)
                return
        j = lex_arity[f.head] - len(f.ctype.slots)
        arc = (f.head, j, a.head)
        if arc not in arcs:
            arcs[arc] = scorer.arc(by_id[f.head], j, by_id[a.head], nodes)
        push(Edge(result, f, a, j, arcs[arc]))

    for n in nodes:
        push(Edge(Item(n.id, frozenset([n.id]), n.ctype)))
    while agenda:
        e = agenda.popleft()
        turn[e] = len(turn)
        if e.ctype.is_atom:
            keys = [(e.ctype.result, h) for h in (None, *(e.idx & hyps))]
            for key in keys:
                arguments[key].append(e)
            for f in sorted((f for key in keys for f in functors.get(key, ())), key=turn.get):
                combine(f, e)
        else:
            slot = e.ctype.slots[0]
            key = (slot.atom, slot.alpha[0] if slot.alpha else None)
            functors[key].append(e)
            for a in arguments.get(key, ()):
                combine(e, a)
    every = frozenset(by_id)
    forest.goals = [it for it in forest.items
                    if it.idx == every and it.ctype == CType((), axiom)]
    return forest


# ---------------------------------------------------------------- readings

@dataclass
class Derivation:
    edge: Edge
    children: tuple = ()       # (Derivation of fun, Derivation of arg)
    score: float = 0.0

    def arcs(self) -> list[tuple]:
        """The arcs (head, slot, dep, score) of the reading, top-down."""
        if self.edge.lexical:
            return []
        e = self.edge
        return [(e.fun.head, e.slot, e.arg.head, e.score)] + self.children[0].arcs() + self.children[1].arcs()

    def term(self, node: dict, leaf=None) -> Term:
        """The term of the derivation tree; `leaf(node)` gives the term of a
        lexical leaf (by default its meaning)."""
        if self.edge.lexical:
            n = node[self.edge.result.head]
            return leaf(n) if leaf else n.term
        f, a = (c.term(node, leaf) for c in self.children)
        for h in reversed(self.edge.fun.ctype.slots[0].alpha):
            a = Lam(node[h].term.name, a)
        return App(f, a)


def count(forest: Forest, item: Item) -> int:
    """The inside recursion N(χ) = Σ N(f) N(a)."""
    @lru_cache(None)
    def n(it):
        return sum(1 if e.lexical else n(e.fun) * n(e.arg) for e in forest.items[it])
    return n(item)


def kbest(forest: Forest, item: Item, k: int, memo: Optional[dict] = None) -> list[Derivation]:
    """The k best derivations of an item, best first (k=1 is Viterbi). `memo`
    keeps the results for the other items of the forest, for the same k."""
    memo = {} if memo is None else memo

    def best(it) -> list[Derivation]:
        if it in memo:
            return memo[it]
        cands = []
        for e in forest.items[it]:
            if e.lexical:
                cands.append(Derivation(e, (), 0.0))
                continue
            fs, as_ = best(e.fun), best(e.arg)
            for df, da in itertools.product(fs, as_):
                cands.append(Derivation(e, (df, da), df.score + da.score + e.score))
        memo[it] = heapq.nlargest(k, cands, key=lambda d: d.score)
        return memo[it]

    return best(item)


def number_variables(term: Term) -> Term:
    """Rename the bound variables x1, x2, ... in binding order (left to right,
    outermost first), for display. The result is α-equivalent to `term`; free
    variables keep their names and are never captured."""
    taken = free_vars(term)
    names = (f"x{i}" for i in itertools.count(1))

    def fresh() -> str:
        return next(n for n in names if n not in taken)

    def go(t: Term, env: dict) -> Term:
        if isinstance(t, Var):
            return Var(env.get(t.name, t.name))
        if isinstance(t, Lam):
            x = fresh()
            return Lam(x, go(t.body, {**env, t.param: x}), t.param_type)
        if isinstance(t, App):
            return App(go(t.fun, env), go(t.arg, env))
        if isinstance(t, Let):
            value = go(t.value, env)
            x = fresh()
            return Let(x, value, go(t.body, {**env, t.name: x}))
        if isinstance(t, If):
            return If(go(t.cond, env), go(t.then, env), go(t.else_, env))
        if isinstance(t, Prim):
            return Prim(t.op, go(t.left, env), go(t.right, env))
        return t

    return go(term, {})


@dataclass
class Reading:
    score: float
    term: Term                 # β-normal form
    arcs: list                 # [(head, slot, dep, score)]
    nodes: list
    derivation: Derivation

    def show_arcs(self) -> str:
        node = {n.id: n for n in self.nodes}
        return ", ".join(f"{node[h]} -{j}-> {node[d]}" for h, j, d, _ in self.arcs)


def reading(d: Derivation, nodes: list) -> Reading:
    term = number_variables(normalize(d.term({n.id: n for n in nodes})))
    return Reading(d.score, term, d.arcs(), nodes, d)


@dataclass
class Analysis:
    """The complete forests of a sentence, one per choice of lexical entries."""
    tokens: list
    forests: list

    def readings(self, k: int = 5) -> list[Reading]:
        out = []
        for forest in self.forests:
            memo = {}
            out += [(d, forest) for g in forest.goals for d in kbest(forest, g, k, memo)]
        out.sort(key=lambda r: -r[0].score)
        return [reading(d, forest.nodes) for d, forest in out[:k]]

    def count(self) -> int:
        return sum(count(f, g) for f in self.forests for g in f.goals)


# ------------------------------------------------------------ choices of entries

def lookup(tokens: list[Token], lexicon: Lexicon) -> list[list]:
    """The entries of each token."""
    if not tokens:
        raise NoParse("nothing to parse")
    entries = [lexicon.lookup(t) for t in tokens]
    unknown = [str(t) for t, es in zip(tokens, entries) if not es]
    if unknown:
        raise NoParse("no entry for " + ", ".join(unknown))
    return entries


def node_choices(entries: list[list], tokens: list[Token], axiom: Atom):
    """The nodes of each choice of entries that can have a reading: every
    reading uses every node and fills every slot once, so each atom must be
    produced as many times as it is consumed, once more for the axiom. The
    balance of a choice is the sum of those of its entries, and `rest[i]` has
    the balances that the entries of the tokens from i on can reach."""
    def balance(token, entry) -> Counter:
        nodes = build_nodes([token], [entry])
        n = Counter(node.ctype.result for node in nodes)
        n.subtract(slot.atom for node in nodes for slot in node.ctype.slots)
        return n

    def add(m, n) -> frozenset:
        total = Counter(dict(m))
        total.update(n)
        return frozenset((a, x) for a, x in total.items() if x)

    balances = [[balance(t, e) for e in es] for t, es in zip(tokens, entries)]
    rest = [{frozenset()}]
    for bs in reversed(balances):
        rest.insert(0, {add(m, b) for m in rest[0] for b in bs})

    def go(i: int, chosen: list, needed: frozenset):
        if needed not in rest[i]:
            return
        if i == len(tokens):
            yield build_nodes(tokens, chosen)
            return
        for e, b in zip(entries[i], balances[i]):
            yield from go(i + 1, chosen + [e], add(needed, {a: -x for a, x in b.items()}))

    return go(0, [], frozenset({(axiom, 1)}))


def explain(tokens: list[Token], lexicon: Lexicon, scorer: Scorer, axiom: Atom,
            limit: int = 5000) -> str:
    """Why a sentence has no reading: the types that it has, if any, in place
    of the axiom. It takes complete forests, so we stop after `limit` items."""
    entries = lookup(tokens, lexicon)
    choices = list(node_choices(entries, tokens, axiom)) or (
        build_nodes(tokens, list(es)) for es in itertools.product(*entries))
    types = set()
    try:
        for nodes in choices:
            forest = build_forest(nodes, scorer, axiom, limit=limit)
            limit -= len(forest.items)
            types |= {str(it.ctype) for it in forest.items if len(it.idx) == len(nodes)}
    except TooLarge:
        return f"no reading of type {axiom} uses every word and hypothesis exactly once"
    if types:
        return (f"no reading of type {axiom}; using every node once gives only "
                + ", ".join(sorted(types)))
    return "no way to use every word and hypothesis exactly once"


def analyse(tokens: list[Token], lexicon: Lexicon, scorer: Scorer, axiom="t",
            prune: bool = False) -> Analysis:
    """The complete forests of a sentence (exhaustive search)."""
    if isinstance(axiom, str):
        axiom = Atom(axiom)
    forests = [build_forest(nodes, scorer, axiom, prune)
               for nodes in node_choices(lookup(tokens, lexicon), tokens, axiom)]
    if not any(f.goals for f in forests):
        raise NoParse(explain(tokens, lexicon, scorer, axiom))
    return Analysis(tokens, forests)

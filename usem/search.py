"""A* search for the best reading, and the next ones on demand (Appendix B of
doc/usem.tex).

Every reading fills each slot once and uses each node once, the root included
if a node ⊤ takes it. So a reading is an assignment of the nodes to the slots,
and the best assignment, found by the Hungarian algorithm, scores at least as
much as the best reading. Its dual values u (slots) and v (nodes) turn the
scores into costs that are never negative:

    c(r, j, r') = u(r, j) + v(r') - w(r, j, r')      score = C - sum of costs

The agenda returns the item with the highest bound C - cost - outside, where
`outside` is the cost of the best assignment of what the item leaves, computed
when the item reaches the top. The first goal is the best reading. The forest
is kept, and grows only when the next reading may need it
(`Search.derivation`).

Inside the search an item is (choice, head, number of filled slots, node set),
where the node set is a bit mask and `choice` a choice of lexical entries; the
head and the filled slots give its type.
"""
from __future__ import annotations

import heapq
import itertools
from collections import defaultdict
from typing import Optional

from .chart import Derivation, Edge, Item, NoParse, Reading, explain, lookup, node_choices, reading
from .ftypes import Atom, CType
from .lexicon import Lexicon, Token
from .nodes import Node
from .scoring import Scorer

INF = float("inf")
EPS = 1e-9                # costs that differ by less are equal


def hungarian(w: list[list[Optional[float]]]):
    """The best assignment of the columns to the rows of a square matrix,
    where None is a forbidden pair. Returns the dual values (u, v), with
    u[i] + v[j] >= w[i][j], and equality on the assignment, whose value is
    sum(u) + sum(v); or None if every assignment uses a forbidden pair."""
    n = len(w)
    big = max((abs(x) for row in w for x in row if x is not None), default=0)
    bad = 2 * (n + 1) * (big + 1)
    cost = [[bad if x is None else -x for x in row] for row in w]
    u, v = [0.0] * (n + 1), [0.0] * (n + 1)        # rows and columns from 1
    row_of, way = [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        row_of[0], j0 = i, 0
        least, used = [INF] * (n + 1), [False] * (n + 1)
        while row_of[j0]:
            used[j0] = True
            i0, delta, j1 = row_of[j0], INF, 0
            for j in range(1, n + 1):
                if not used[j]:
                    c = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if c < least[j]:
                        least[j], way[j] = c, j0
                    if least[j] < delta:
                        delta, j1 = least[j], j
            for j in range(n + 1):
                if used[j]:
                    u[row_of[j]] += delta
                    v[j] -= delta
                else:
                    least[j] -= delta
            j0 = j1
        while j0:
            row_of[j0], j0 = row_of[way[j0]], way[j0]
    if any(w[row_of[j] - 1][j - 1] is None for j in range(1, n + 1)):
        return None
    return [-x for x in u[1:]], [-x for x in v[1:]]


class Costs:
    """The arc costs c and the constant C of one choice of entries. Nodes are
    numbered from 0; `feasible` is False if there is no assignment."""

    def __init__(self, nodes: list[Node], scorer: Scorer, axiom: Atom):
        scorer.prepare(nodes)
        number = {n.id: i for i, n in enumerate(nodes)}
        self.nodes, self.full = nodes, (1 << len(nodes)) - 1
        self.result = [n.ctype.result for n in nodes]
        # a slot: its atom, the set of its hypotheses, the first one
        self.slots = [[(s.atom, sum(1 << number[h] for h in s.alpha),
                        number[s.alpha[0]] if s.alpha else None) for s in n.ctype.slots]
                      for n in nodes]
        self.hyps = [i for i, n in enumerate(nodes) if n.kind == "hyp"]
        self.several = [(1 << i, sets) for i, slots in enumerate(self.slots)
                        if len(sets := [a for _, a, _ in slots if a]) > 1]
        rows = [(r, j) for r, slots in enumerate(self.slots) for j in range(len(slots))]
        self.home = {h: (r, j) for r, j in rows for h in self.hyps if self.slots[r][j][1] >> h & 1}
        self.score = {}
        for r, j in rows:
            for d in range(len(nodes)):
                if self._admissible(r, j, d):
                    w = scorer.arc(nodes[r], j, nodes[d], nodes)
                    if w > -INF:
                        self.score[r, j, d] = w
        matrix = [[self.score.get((r, j, d)) for d in range(len(nodes))] for r, j in rows]
        matrix.append([0.0 if t == axiom else None for t in self.result])     # the slot of ⊤
        duals = hungarian(matrix) if len(matrix) == len(nodes) else None
        self.feasible = duals is not None
        if self.feasible:
            u, v = duals
            self.C = sum(u) + sum(v)
            slot = dict(zip(rows, u))
            self.cost = {(r, j, d): max(0.0, slot[r, j] + v[d] - w)
                         for (r, j, d), w in self.score.items()}
            self.root = {d: max(0.0, u[-1] + v[d]) for d, t in enumerate(self.result) if t == axiom}

    def _admissible(self, r: int, j: int, d: int) -> bool:
        """Can d fill slot j of r in a reading?"""
        atom, alpha, _ = self.slots[r][j]
        if d == r or self.result[d] != atom:
            return False
        if d in self.home and self.home[d][0] == r and self.home[d][1] != j:
            return False                           # a hypothesis of another slot of r
        if not self.slots[d] and alpha & ~(1 << d):
            return False                           # d alone lacks a hypothesis
        while r in self.home:                      # d is above r
            r = self.home[r][0]
            if r == d:
                return False
        return True

    def hopeless(self, head: int, filled: int, used: int) -> bool:
        """Is the item in no reading? (See chart._hopeless.)"""
        return (any(used & alpha for _, alpha, _ in self.slots[head][filled:])
                or any(not used & word and sum(1 for a in sets if used & a) > 1
                       for word, sets in self.several))

    def outside(self, head: int, filled: int, used: int) -> Optional[float]:
        """The cost of the best assignment of what the item leaves: the other
        nodes and the item, seen as one node, to the slots still to fill. None
        if there is none: the item is in no reading."""
        if used == self.full:
            return self.root.get(head)
        others = [i for i in range(len(self.nodes)) if not used >> i & 1]
        complete = filled == len(self.slots[head])
        # the slots that must contain the item: they bind one of its hypotheses
        above = [self.home[h] for h in self.hyps
                 if used >> h & 1 and not used >> self.home[h][0] & 1]

        def fits(r, j):                            # the item in slot j of r: scope
            return (not (complete and self.slots[r][j][1] & ~used)
                    and all(j == k for b, k in above if b == r))

        def row(r, j):
            costs = [self.cost.get((r, j, d)) for d in (head, *others)]
            if not fits(r, j):
                costs[0] = None
            return [None if c is None else -c for c in costs]

        matrix = [row(head, j) for j in range(filled, len(self.slots[head]))]
        matrix += [row(r, j) for r in others for j in range(len(self.slots[r]))]
        top = [self.root.get(d) for d in (None if above else head, *others)]
        matrix.append([None if c is None else -c for c in top])
        duals = hungarian(matrix)
        return None if duals is None else -sum(duals[0]) - sum(duals[1])


class Search:
    """The readings of a sentence, best first, computed on demand."""

    def __init__(self, choices: list[list[Node]], scorer: Scorer, axiom: Atom):
        self.choices = [c for ns in choices if (c := Costs(ns, scorer, axiom)).feasible]
        self.cost = {}                             # item -> cost of its best derivation
        self.outside = {}                          # item -> cost of what it leaves, if known
        self.edges = defaultdict(list)             # item -> [(functor, argument, arc cost)]
        self.goals = []                            # [(goal item, None, - its bound's constant)]
        self.done = set()                          # the chart
        self.agenda, self.tick = [], itertools.count()
        # the chart, indexed as in chart.build_forest
        self.arguments, self.functors = defaultdict(list), defaultdict(list)
        self.streams = {}
        self.top = Stream(self, None, self.goals)
        for k, c in enumerate(self.choices):
            for i in range(len(c.nodes)):
                self._push((k, i, 0, 1 << i), 0.0, None)

    @property
    def size(self) -> int:
        """The number of items built so far."""
        return len(self.cost)

    # ------------------------------------------------------------ the agenda

    def _push(self, item, cost: float, edge):
        self.edges[item].append(edge)
        if item not in self.cost or cost < self.cost[item] - EPS:
            self.cost[item] = cost
            # highest bound first; then the largest items, which are closer to a goal
            bound = cost + self.outside.get(item, 0.0) - self.choices[item[0]].C
            heapq.heappush(self.agenda, (bound, -item[3].bit_count(), next(self.tick), item))

    def _limit(self) -> float:
        """Minus the highest bound in the agenda, computed for the first item."""
        while self.agenda:
            bound, size, tick, item = self.agenda[0]
            c = self.choices[item[0]]
            if item not in self.done and item not in self.outside:
                outside = c.outside(*item[1:])
                if outside is None:                # in no reading
                    self.done.add(item)
                else:
                    self.outside[item] = outside
            if item in self.done:
                heapq.heappop(self.agenda)
                continue
            real = self.cost[item] + self.outside[item] - c.C
            if real <= bound + EPS:
                return bound
            heapq.heapreplace(self.agenda, (real, size, tick, item))
        return INF

    def _step(self):
        """Combine the first item of the agenda, left there by `_limit`, with
        the chart."""
        item = heapq.heappop(self.agenda)[3]
        self.done.add(item)
        k, head, filled, used = item
        c = self.choices[k]
        if filled < len(c.slots[head]):
            atom, _, first = c.slots[head][filled]
            key = (k, atom, first)
            self.functors[key].append(item)
            for a in self.arguments.get(key, ()):
                self._combine(c, item, a)
        elif used == c.full:
            self.goals.append((item, None, c.root[head] - c.C))
        else:
            keys = [(k, c.result[head], h) for h in (None, *(h for h in c.hyps if used >> h & 1))]
            for key in keys:
                self.arguments[key].append(item)
            for key in keys:
                for f in self.functors.get(key, ()):
                    self._combine(c, f, item)

    def _combine(self, c: Costs, f, a):
        k, head, filled, used = f
        alpha = c.slots[head][filled][1]
        if used & a[3] or alpha & ~a[3]:           # linearity, scope
            return
        cost = c.cost.get((head, filled, a[1]))
        if cost is None:
            return
        item = (k, head, filled + 1, used | a[3])
        if item not in self.cost and c.hopeless(*item[1:]):
            return
        self._push(item, self.cost[f] + self.cost[a] + cost, (f, a, cost))

    # ------------------------------------------------------------ readings

    def stream(self, item) -> "Stream":
        if item not in self.streams:
            self.streams[item] = Stream(self, item, self.edges[item])
        return self.streams[item]

    def derivation(self, n: int) -> Optional[tuple]:
        """The n-th best derivation of a goal, from 0, or None. It is taken
        from the forest if no item of the agenda has a higher bound; otherwise
        the search goes on."""
        while True:
            limit = self._limit()
            d = self.top.get(n, limit + EPS) if self.goals else None
            if d or limit == INF:
                return d
            self._step()

    def reading(self, n: int) -> Optional[Reading]:
        d = self.derivation(n)
        if d is None:
            return None
        c = self.choices[d[1][0][0]]
        return reading(self._derivation(c, d[1][0], d[2]), c.nodes)

    def readings(self, k: int = 5) -> list[Reading]:
        """The k best readings."""
        return list(itertools.takewhile(bool, map(self.reading, range(k))))

    def _derivation(self, c: Costs, item, d) -> Derivation:
        """The derivation d of an item, as a derivation of the packed forest."""
        def convert(item):
            _, head, filled, used = item
            node = c.nodes[head]
            return Item(node.id, frozenset(n.id for i, n in enumerate(c.nodes) if used >> i & 1),
                        CType(node.ctype.slots[filled:], node.ctype.result))
        _, edge, df, da = d
        if edge is None:
            return Derivation(Edge(convert(item)))
        f, a, _ = edge
        fun, arg = self._derivation(c, f, df), self._derivation(c, a, da)
        w = c.score[f[1], f[2], a[1]]
        return Derivation(Edge(convert(item), fun.edge.result, arg.edge.result, f[2], w),
                          (fun, arg), fun.score + arg.score + w)


class Stream:
    """The derivations of an item, cheapest first, computed on demand (lazy
    k-best extraction, Huang and Chiang 2005) from hyperedges that the search
    may still be adding. A derivation is (cost, edge, functor's, argument's).
    The item is None for the readings, whose hyperedges are the goals."""

    def __init__(self, search: Search, item, edges: list):
        self.search, self.item, self.edges = search, item, edges
        self.found, self.heap = [], []
        self.seen = 0                              # hyperedges already looked at
        self.waiting, self.limit = [], -INF        # candidates that cost more than limit

    def get(self, n: int, limit: float) -> Optional[tuple]:
        """The n-th derivation if a reading that contains it can cost at most
        `limit`. The forest must contain all such derivations."""
        if n < len(self.found):
            return self.found[n]
        if limit > self.limit:                     # otherwise they would fail again
            waiting, self.waiting, self.limit = self.waiting, [], limit
            for candidate in waiting:
                self._add(*candidate, limit)
        while self.seen < len(self.edges):
            self.seen += 1
            self._add(self.edges[self.seen - 1], 0, 0, limit)
        most = limit if self.item is None else limit - self.search.outside[self.item]
        while len(self.found) <= n:
            if not self.heap or self.heap[0][0] > most:
                return None
            cost, _, edge, i, j, df, da = heapq.heappop(self.heap)
            self.found.append((cost, edge, df, da))
            if edge is not None:                   # the neighbours, each reached once
                if j == 0:
                    self._add(edge, i + 1, 0, limit)
                if edge[1] is not None:
                    self._add(edge, i, j + 1, limit)
        return self.found[n]

    def _add(self, edge, i: int, j: int, limit: float):
        """The candidate made of the i-th derivation of the functor and the
        j-th of the argument."""
        tick = next(self.search.tick)
        if edge is None:                           # an initial item
            heapq.heappush(self.heap, (0.0, tick, None, 0, 0, None, None))
            return
        f, a, cost = edge
        if self.item is None:                               # a cost inside the choice of entries
            limit += self.search.choices[f[0]].C
        df = self.search.stream(f).get(i, limit)
        da = self.search.stream(a).get(j, limit) if a is not None else (0.0,)
        if df is None or da is None:
            self.waiting.append((edge, i, j))
        else:
            heapq.heappush(self.heap, (df[0] + da[0] + cost, tick, edge, i, j, df, da))


def search(tokens: list[Token], lexicon: Lexicon, scorer: Scorer, axiom="t") -> Search:
    """The search for the readings of a sentence; NoParse if there is none."""
    if isinstance(axiom, str):
        axiom = Atom(axiom)
    s = Search(list(node_choices(lookup(tokens, lexicon), tokens, axiom)), scorer, axiom)
    if s.derivation(0) is None:
        raise NoParse(explain(tokens, lexicon, scorer, axiom))
    return s

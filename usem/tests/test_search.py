"""The A* search, checked against the exhaustive search of chart.py."""
import random
import re
from itertools import permutations
from pathlib import Path

import pytest

from usem import NoParse, analyse, parse_tokens
from usem.drterm import Session
from usem.search import hungarian, search

SAMPLE = Path(__file__).parents[1] / "sample.usem"
SENTENCES = list(dict.fromkeys(
    re.findall(r"^#   :parse (.*?)(?:\s{2,}.*)?$", SAMPLE.read_text(encoding="utf-8"), re.M)))
LONG = "a student reads a red book and a student reads a blue book"


@pytest.fixture(scope="module")
def sample():
    s = Session()
    s.load(str(SAMPLE))
    return s


def reading_set(readings):
    """Each reading as its entries and its arcs."""
    return {(tuple(str(n.entry) for n in r.nodes if n.entry), frozenset(a[:3] for a in r.arcs))
            for r in readings}


def compare(sentence, lexicon, scorer, axiom="d", k=60, all_up_to=600):
    """The same scores in the same order; the same readings if we take them all."""
    tokens = parse_tokens(sentence)
    full = analyse(tokens, lexicon, scorer, axiom, prune=True)
    found, n = search(tokens, lexicon, scorer, axiom), full.count()
    k = n if n <= all_up_to else k
    best, ref = found.readings(k), full.readings(k)
    assert [r.score for r in best] == pytest.approx([r.score for r in ref])
    assert len(reading_set(best)) == len(best) == k
    for r in best:
        assert r.score == pytest.approx(sum(a[3] for a in r.arcs))
    if k == n:
        assert reading_set(best) == reading_set(ref)
        assert {str(r.term) for r in best} == {str(r.term) for r in ref}
        assert found.reading(n) is None


def test_hungarian():
    rng = random.Random(1)
    for _ in range(300):
        n = rng.randint(1, 5)
        w = [[None if rng.random() < .3 else rng.randint(-9, 9) / 2 for _ in range(n)]
             for _ in range(n)]
        values = [sum(w[i][j] for i, j in enumerate(p)) for p in permutations(range(n))
                  if all(w[i][j] is not None for i, j in enumerate(p))]
        duals = hungarian(w)
        assert (duals is None) == (not values)
        if values:
            u, v = duals
            assert sum(u) + sum(v) == pytest.approx(max(values))
            assert all(u[i] + v[j] >= w[i][j] - 1e-9
                       for i in range(n) for j in range(n) if w[i][j] is not None)


@pytest.mark.parametrize("sentence", SENTENCES)
def test_same_readings_as_the_exhaustive_search(sample, sentence):
    compare(sentence, sample.lexicon, sample.scorer)


class RandomScorer:
    """Any weights, not only those of our rules."""
    def __init__(self, seed):
        self.seed = seed

    def prepare(self, nodes):
        pass

    def arc(self, head, slot, dep, nodes=()):
        return random.Random(f"{self.seed} {head.id} {slot} {dep.id}").uniform(-5, 5)


@pytest.mark.parametrize("seed", range(5))
def test_same_readings_with_random_weights(sample, seed):
    for sentence in ("john sleeps quietly in paris", "a student reads a red book",
                     "every farmer who owns a donkey feeds it", "john is not happy"):
        compare(sentence, sample.lexicon, RandomScorer(seed))


def check_costs(s):
    """An item is combined only when its best derivation is known, and its
    bound is not higher than those of its parts."""
    for item, edges in s.edges.items():
        if item in s.outside:
            for f, a, cost in filter(None, edges):
                assert s.cost[f] + s.cost[a] + cost >= s.cost[item] - 1e-6
                for part in (f, a):
                    assert (s.cost[part] + s.outside[part]
                            <= s.cost[f] + s.cost[a] + cost + s.outside[item] + 1e-6)
    for item in s.done & s.outside.keys():
        costs = [0.0 if e is None else s.cost[e[0]] + s.cost[e[1]] + e[2] for e in s.edges[item]]
        assert s.cost[item] == pytest.approx(min(costs), abs=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_bounds(sample, seed):
    for scorer in (sample.scorer, RandomScorer(seed)):
        for sentence in SENTENCES[seed::5]:
            s = search(parse_tokens(sentence), sample.lexicon, scorer, "d")
            s.readings(20)
            check_costs(s)


def test_long_sentences_and_the_figures_of_the_document(sample):
    s = search(parse_tokens(LONG), sample.lexicon, sample.scorer, "d")
    sizes = []
    for n in (0, 1, 2, 9):
        s.reading(n)
        sizes.append(s.size)
    assert sizes == [201, 201, 204, 249]


def test_no_reading(sample):
    messages = []
    for parse in (analyse, search):
        for sentence in ("john", "john likes", "red", "a student a red book a blue book reads"):
            with pytest.raises(NoParse) as e:
                parse(parse_tokens(sentence), sample.lexicon, sample.scorer, "d")
            messages.append(str(e.value))
    assert messages[:4] == messages[4:]
    assert "-> d" in messages[2]


def test_an_excluded_arc_is_in_no_reading():
    s = Session()
    s.handle('entry john : e = "john"; entry mary : e = "mary";'
             "entry loves[pos=V] : e -> e -> t = (lambda (x y) love x y);"
             "rule [pos=V] -0-> [word=mary] = log(dist - dist)")
    assert [str(r.term) for r in search(parse_tokens("john loves mary"), s.lexicon, s.scorer)
            .readings(5)] == ['love "john" "mary"']

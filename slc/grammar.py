"""A sentence parser: from a string of words to the meanings of the sentence.

1. The sentence is split into words (lowercased, punctuation dropped).
2. Each word is looked up in the lexicon; a word may have several entries.
3. A CKY chart combines neighbouring constituents bottom-up. There are two
   grammars to choose from:

   "ab"     AB categorial grammar (the default). Constituents combine by
            forward application    X/Y  Y   =>  X
            backward application   Y  X\\Y  =>  X
            Every entry needs a category. A sentence is a constituent of
            category S, the axiom (start symbol), unless another axiom is
            given.

   "types"  Type-driven composition (Heim & Kratzer's Functional
            Application). Two neighbours combine when one has type A -> B
            and the other type A, whichever comes first. Categories are
            ignored and word order is not enforced. A sentence is a
            constituent of type Bool (or, with another axiom, of the type
            declared for it with `category`). Every entry needs a type.

   With axiom=None (ANY_AXIOM) any constituent that spans the whole input
   is a reading, whatever its category or type: handy for debugging a
   lexicon, or for parsing phrases rather than sentences.

   In both cases the meaning of a combination is the function applied to
   the argument: App(meaning of functor, meaning of argument).
4. Each complete analysis is a reading. By default its meaning is shown in
   β-normal form (its logical form); with output="eval" it is evaluated in
   the model instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .syntax import Term, App, Category, CAtom, CSlash, Type, TArrow, TBool
from .lexicon import Lexicon, Entry
from .normalize import normalize
from .typechecker import typeof, TypeCheckError, category_type, CATEGORIES


class SentenceParseError(Exception):
    pass


GOAL_CATEGORY = CAtom("S")    # the default axiom
GOAL_TYPE = TBool()
ANY_AXIOM = None              # axiom=ANY_AXIOM: accept any category or type


def category_atoms(cat: Optional[Category]) -> set[str]:
    """The atomic categories a category is built from."""
    if isinstance(cat, CAtom):
        return {cat.name}
    if isinstance(cat, CSlash):
        return category_atoms(cat.result) | category_atoms(cat.arg)
    return set()


def lexicon_atoms(lexicon: Lexicon) -> set[str]:
    """The atomic categories (the nonterminals) used by the lexicon."""
    return set().union(*(category_atoms(e.category) for e in lexicon))


def goal_type(axiom: Category, tenv: Optional[dict]) -> Type:
    """What the type-driven grammar looks for, given an axiom: the type
    declared for it with `category`, or Bool for an undeclared S."""
    declared = category_type(axiom, (tenv or {}).get(CATEGORIES, {}))
    if declared is not None:
        return declared
    if axiom == GOAL_CATEGORY:
        return GOAL_TYPE
    raise SentenceParseError(f"the axiom {axiom} has no declared type, which the 'types' "
                             f"grammar needs: declare it, e.g. category {axiom} : e")


def tokenize(sentence: str) -> list[str]:
    """Words, lowercased; punctuation is dropped."""
    return re.findall(r"[\w'-]+", sentence.lower())


@dataclass(eq=False)
class Item:
    """A constituent in the chart: a leaf (one lexical entry) or the
    combination of a functor and an argument."""
    category: Optional[Category]
    type: Optional[Type]
    term: Term
    entry: Optional[Entry] = None        # for leaves
    fun: Optional["Item"] = None         # for combinations
    arg: Optional["Item"] = None
    left_first: bool = True              # was the functor on the left?

    def key(self):
        return (self.category, self.type, self.term)

    def tree(self, labels: bool) -> str:
        """A bracketing: [john sleeps], or with labels [S [NP john] [S\\NP sleeps]]."""
        if self.entry is not None:
            inside = self.entry.word
        else:
            left, right = (self.fun, self.arg) if self.left_first else (self.arg, self.fun)
            inside = f"{left.tree(labels)} {right.tree(labels)}"
        if labels and self.category is not None:
            return f"[{self.category} {inside}]"
        return inside if self.entry is not None else f"[{inside}]"

    def evaluate(self, env=None):
        """The value of this constituent. Word meanings are evaluated in env,
        the current environment, so that a name redefined after the word was
        declared gets its new value. Without env, the value computed when the
        word was declared is used."""
        from .evaluator import apply, evaluate
        if self.entry is not None:
            return evaluate(self.entry.term, env) if env is not None else self.entry.value
        return apply(self.fun.evaluate(env), self.arg.evaluate(env))


@dataclass
class Reading:
    tree: str
    category: Optional[Category]
    type: Optional[Type]
    term: Term                     # the composed meaning, before normalization
    item: Item = field(repr=False)

    def normal_form(self) -> Term:
        return normalize(self.term)

    def value(self, env=None) -> Any:
        return self.item.evaluate(env)


def parse_sentence(sentence: str, lexicon: Lexicon, grammar: str = "ab",
                   tenv: Optional[dict] = None, labels: bool = False,
                   axiom: Optional[Category] = GOAL_CATEGORY) -> list[Reading]:
    """All readings of the sentence. Raises SentenceParseError when a word is
    unknown, an entry lacks what the grammar needs, or nothing spans the
    sentence.

    A reading is an analysis of the whole sentence as the axiom (S by
    default); with axiom=ANY_AXIOM (None), any analysis of the whole sentence.

    Each reading's tree is a plain bracketing, [john [loves mary]]. With
    labels=True (AB grammar only) each bracket carries its category,
    [S [NP john] [S\\NP [(S\\NP)/NP loves] [NP mary]]]."""
    if grammar not in ("ab", "types"):
        raise ValueError(f"unknown grammar {grammar!r} (use 'ab' or 'types')")
    goal = None
    if axiom is not ANY_AXIOM:
        goal = axiom if grammar == "ab" else goal_type(axiom, tenv)
    words = tokenize(sentence)
    if not words:
        raise SentenceParseError("nothing to parse")
    unknown = sorted({w for w in words if not lexicon.lookup(w)})
    if unknown:
        raise SentenceParseError("not in the lexicon: " + ", ".join(unknown))

    n = len(words)
    chart: list[list[list[Item]]] = [[[] for _ in range(n + 1)] for _ in range(n + 1)]
    for i, w in enumerate(words):
        chart[i][i + 1] = [_leaf(e, grammar, tenv) for e in lexicon.lookup(w)]

    for width in range(2, n + 1):
        for i in range(0, n - width + 1):
            j = i + width
            seen = set()
            for k in range(i + 1, j):
                for left in chart[i][k]:
                    for right in chart[k][j]:
                        for item in _combine(left, right, grammar):
                            if item.key() not in seen:
                                seen.add(item.key())
                                chart[i][j].append(item)

    complete = chart[0][n]
    if goal is None:
        readings = complete
    elif grammar == "ab":
        readings = [it for it in complete if it.category == goal]
    else:
        readings = [it for it in complete if it.type == goal]
    if not readings:
        if complete:
            found = sorted({str(it.category if grammar == "ab" else it.type) for it in complete})
            raise SentenceParseError(f"no analysis as {goal}; the whole sentence can only be "
                                     + ", ".join(found))
        raise SentenceParseError("no analysis spans the whole sentence")
    labels = labels and grammar == "ab"
    return [Reading(it.tree(labels), it.category, it.type, it.term, it) for it in readings]


def _leaf(entry: Entry, grammar: str, tenv: Optional[dict]) -> Item:
    if grammar == "ab" and entry.category is None:
        raise SentenceParseError(f"'{entry.word}' has an entry without a category "
                                 f"(needed by the AB grammar; try the 'types' grammar)")
    # Type the meaning in the current type environment, so that names
    # redefined since the word was declared are seen with their new type.
    t = None
    if tenv is not None:
        try:
            t = typeof(entry.term, tenv)
        except TypeCheckError:
            t = None
    if t is None:
        t = entry.type
    if grammar == "types" and t is None:
        raise SentenceParseError(f"'{entry.word}' has an entry without a type "
                                 f"(the 'types' grammar needs typed entries)")
    return Item(entry.category, t, entry.term, entry=entry)


def _combine(left: Item, right: Item, grammar: str):
    """The items that left and right (adjacent, in this order) can form."""
    pairs = []   # (functor, argument, result category, functor on the left?)
    if grammar == "ab":
        if isinstance(left.category, CSlash) and left.category.slash == "/" \
                and left.category.arg == right.category:
            pairs.append((left, right, left.category.result, True))
        if isinstance(right.category, CSlash) and right.category.slash == "\\" \
                and right.category.arg == left.category:
            pairs.append((right, left, right.category.result, False))
    else:
        if isinstance(left.type, TArrow) and left.type.arg == right.type:
            pairs.append((left, right, None, True))
        if isinstance(right.type, TArrow) and right.type.arg == left.type:
            pairs.append((right, left, None, False))

    for fun, arg, category, left_first in pairs:
        t = None
        if fun.type is not None and arg.type is not None:
            if not (isinstance(fun.type, TArrow) and fun.type.arg == arg.type):
                continue        # categories fit but meanings do not: no combination
            t = fun.type.res
        yield Item(category, t, App(fun.term, arg.term), fun=fun, arg=arg, left_first=left_first)

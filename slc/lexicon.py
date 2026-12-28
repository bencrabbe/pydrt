"""The lexicon: words mapped to their entries (category and meaning).

`word` declarations add entries; the sentence parser (grammar.py) reads
them. The lexicon lives in the environment next to the model, so each
program or REPL session has its own.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .syntax import Category, Term, Type


@dataclass(eq=False)
class Entry:
    word: str
    category: Optional[Category]   # None: no syntactic category
    term: Term                     # the meaning, as written
    value: Any                     # the meaning, evaluated when declared
    type: Optional[Type] = None    # None: not type-checked (untyped mode)

    def __str__(self):
        cat = f" : {self.category}" if self.category is not None else ""
        return f"{self.word}{cat} = {self.term}"


class Lexicon:
    def __init__(self):
        self.entries: dict[str, list[Entry]] = {}

    def add(self, entry: Entry):
        self.entries.setdefault(entry.word, []).append(entry)

    def lookup(self, word: str) -> list[Entry]:
        return self.entries.get(word, [])

    def __iter__(self):
        for entries in self.entries.values():
            yield from entries

    def __len__(self):
        return sum(len(e) for e in self.entries.values())


LEXICON_NAME = "%lexicon"   # not a valid identifier, so programs cannot see it

"""Fragments for the free-word-order parser.

A fragment is a list of statements separated by ';' (# starts a comment):

    define student = {"john", "mary"}            # slc definitions: the model
    every : (e_s -> t_n) -> (e_s -> t) -> t = (lambda (P Q) forall (...))
    student : e_s -> t_n = student               # word : type = meaning

Meanings are slc terms (slc.parser); names that are not bound in the term
are constants of the logical form, and are evaluated in the model given by
the `define` statements.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from slc.parser import parse, parse_program
from slc.syntax import Term
from slc.evaluator import execute

from .ftypes import Type, parse_type


@dataclass(frozen=True)
class Entry:
    word: str
    type: Type
    term: Term

    def __str__(self):
        return f"{self.word} : {self.type} = {self.term}"


@dataclass
class Fragment:
    entries: dict = field(default_factory=dict)       # word -> [Entry]
    model_src: str = ""                               # the define statements

    def lookup(self, word: str) -> list[Entry]:
        return self.entries.get(word.lower(), [])

    def add(self, entry: Entry):
        self.entries.setdefault(entry.word, []).append(entry)

    def env(self):
        """The slc environment of the model (for evaluating readings)."""
        program = parse_program(self.model_src) if self.model_src.strip() else parse_program("0")
        return execute(program)[1]


def _statements(src: str):
    lines = [line.split("#", 1)[0] for line in src.splitlines()]
    for stmt in "\n".join(lines).split(";"):
        if stmt.strip():
            yield stmt.strip()


def parse_fragment(src: str) -> Fragment:
    frag, defines = Fragment(), []
    for stmt in _statements(src):
        if stmt.startswith("define"):
            defines.append(stmt)
            continue
        word, colon, rest = stmt.partition(":")
        typ, eq, term = rest.partition("=")
        if not colon or not eq or not word.strip().isidentifier():
            raise ValueError(f"expected 'word : type = meaning', got {stmt!r}")
        frag.add(Entry(word.strip().lower(), parse_type(typ), parse(term)))
    frag.model_src = ";\n".join(defines)
    return frag


def load_fragment(path) -> Fragment:
    return parse_fragment(Path(path).read_text(encoding="utf-8"))

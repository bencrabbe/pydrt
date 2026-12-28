"""Tokens with features, lexical entries, and the lexicon interface.

A sentence is a list of tokens, each a form with optional features:

    every[case=nom] student read a[case=acc] book

A lexical entry gives a form a type and a meaning (an slc term), and may
carry features of its own:

    entry every[pos=DET] : (e -> t) -> (e -> t) -> t = (lambda (P Q) ...)

An entry applies to a token when the token's lemma (its `lemma` feature,
else its form) is the entry's form and the features they share agree. The
node built from the pair has the features of both.

The parser only needs `lookup(token) -> [Entry]` (the `Lexicon` protocol):
the manual lexicon below is one implementation; a lexicon extracted from a
tagger or a treebank is another.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from slc.parser import parse as parse_term
from slc.syntax import Term

from .ftypes import Type, parse_type


class SyntaxErr(ValueError):
    pass


_FEAT = re.compile(r"\s*([A-Za-z_][\w-]*)\s*=\s*([^,\]\s]+)\s*")


def parse_features(src: str) -> dict:
    """'case=nom, pos=N'  gives  {'case': 'nom', 'pos': 'N'}."""
    feats = {}
    for part in filter(str.strip, src.split(",")):
        m = _FEAT.fullmatch(part)
        if not m:
            raise SyntaxErr(f"bad feature {part.strip()!r} (expected name=value)")
        feats[m.group(1)] = m.group(2)
    return feats


def show_features(feats: dict) -> str:
    return "[" + ", ".join(f"{k}={v}" for k, v in feats.items()) + "]" if feats else ""


@dataclass(frozen=True)
class Token:
    form: str
    features: tuple = ()       # ((name, value), ...)

    @property
    def feats(self) -> dict:
        return dict(self.features)

    @property
    def lemma(self) -> str:
        return self.feats.get("lemma", self.form).lower()

    def __str__(self):
        return self.form + show_features(self.feats)


_TOKEN = re.compile(r"\s*([^\s\[\]]+)(?:\[([^\]]*)\])?")


def parse_tokens(src: str) -> list[Token]:
    """'every[case=nom] student read'  gives three tokens."""
    tokens, pos, src = [], 0, src.strip()
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m or m.end() == pos:
            raise SyntaxErr(f"bad token at {src[pos:]!r}")
        feats = parse_features(m.group(2)) if m.group(2) else {}
        tokens.append(Token(m.group(1), tuple(feats.items())))
        pos = m.end()
        while pos < len(src) and src[pos].isspace():
            pos += 1
    return tokens


@dataclass(frozen=True)
class Entry:
    form: str
    type: Type
    term: Term
    features: tuple = ()

    @property
    def feats(self) -> dict:
        return dict(self.features)

    def applies_to(self, token: Token) -> bool:
        if token.lemma != self.form:
            return False
        tf = token.feats
        return all(tf[k] == v for k, v in self.features if k in tf)

    def __str__(self):
        return f"{self.form}{show_features(self.feats)} : {self.type} = {self.term}"


class Lexicon(Protocol):
    def lookup(self, token: Token) -> list[Entry]: ...


@dataclass
class ManualLexicon:
    """Entries written by hand (drterm's `entry` statements)."""
    entries: list = field(default_factory=list)

    def add(self, entry: Entry):
        self.entries.append(entry)

    def lookup(self, token: Token) -> list[Entry]:
        return [e for e in self.entries if e.applies_to(token)]

    def __iter__(self):
        return iter(self.entries)


_ENTRY = re.compile(r"entry\s+([^\s\[:]+)\s*(?:\[([^\]]*)\])?\s*:(.*?)=(.*)", re.S)


def parse_entry(src: str) -> Entry:
    """'entry form[feats] : type = term'."""
    m = _ENTRY.fullmatch(src.strip())
    if not m:
        raise SyntaxErr(f"expected 'entry FORM[FEATURES] : TYPE = MEANING', got {src.strip()!r}")
    feats = parse_features(m.group(2)) if m.group(2) else {}
    try:
        term = parse_term(m.group(4).strip())
    except Exception as e:                       # slc.parser.ParseError
        raise SyntaxErr(f"bad meaning {m.group(4).strip()!r}: {e}") from None
    return Entry(m.group(1).lower(), parse_type(m.group(3)), term, tuple(feats.items()))

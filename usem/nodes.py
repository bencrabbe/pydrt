"""The nodes of the candidate graph: words and the hypothesis store.

Words are numbered 1..n in sentence order, hypotheses h1..hm in the order of
their binders (Section 6.2 of doc/usem.tex). Every node has features, used
only by the scores:

    word    id, kind=word, word, lemma, i (position), plus the features of
            its token and of its lexical entry
    hyp     id, kind=hyp, binder (the binder's word), bslot (the binder's
            slot that discharges it), i (the binder's position), plus the
            other features of the binder (case, ...)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from slc.syntax import Term, Var

from .ftypes import CType, compile_type
from .lexicon import Entry, Token

_OWN = {"id", "kind", "word", "lemma", "pos", "i", "binder", "bslot"}


@dataclass
class Node:
    id: str                    # "1".."n" or "h1".."hm"
    kind: str                  # "word" or "hyp"
    position: int              # a hypothesis takes the position of its binder
    ctype: CType               # compiled type
    term: Term                 # the meaning, or the variable x_k of h_k
    features: dict = field(default_factory=dict)
    token: Optional[Token] = None
    entry: Optional[Entry] = None
    binder: Optional[str] = None
    bslot: Optional[int] = None

    @property
    def label(self) -> str:
        return self.token.form if self.token else self.id

    def __str__(self):
        return f"{self.id}:{self.label}" if self.kind == "word" else self.id


def build_nodes(tokens: list[Token], entries: list[Entry]) -> list[Node]:
    """The nodes for one choice of an entry per token: words first, then the
    store. Each hypothesis is compiled in turn, so a higher-order hypothesis
    brings hypotheses of its own."""
    words, store = [], []

    def hypothesis(binder: Node, typ, slot: int) -> str:
        hid = f"h{len(store) + 1}"
        feats = {k: v for k, v in binder.features.items() if k not in _OWN}
        feats.update(id=hid, kind="hyp", binder=binder.features.get("word", binder.id),
                     bslot=str(slot), i=str(binder.position))
        h = Node(hid, "hyp", binder.position, None, Var(f"x{hid[1:]}"), feats,
                 binder=binder.id, bslot=slot)
        store.append(h)
        h.ctype = compile_type(typ, lambda t, j: hypothesis(h, t, j))
        return hid

    for i, (tok, entry) in enumerate(zip(tokens, entries), 1):
        feats = {**entry.feats, **tok.feats}
        feats.update(id=str(i), kind="word", word=tok.form.lower(), lemma=tok.lemma, i=str(i))
        node = Node(str(i), "word", i, None, entry.term, feats, token=tok, entry=entry)
        words.append(node)
        node.ctype = compile_type(entry.type, lambda t, j, node=node: hypothesis(node, t, j))
    return words + store

"""Arc-factored scores (Section 5 of doc/usem.tex).

The parser only needs a `Scorer`: `arc(head, slot, dep, nodes) -> float`,
the weight w(r, j, r') of the arc r -j-> r'. `prepare(nodes)` is called once
per sentence before parsing, so that a scorer can precompute (a neural
scorer would encode the sentence there).

`RuleScorer` is the toy scorer of drterm, the REPL: a sum of hand-written rules

    rule HEAD -SLOT-> DEP {ARC} = WEIGHT

HEAD and DEP are feature patterns on nodes, [] matching any node; SLOT is a
number or *; the optional ARC pattern matches features of the arc itself:
`dir` (left when the dependent comes first, right after, same for equal
positions) and `dist` (the distance between the positions). A value ?x is a
variable: all its occurrences in one rule must have the same value. The
weight may be an expression over dist (last example: prefer short arcs).

    rule [pos=V] -0-> [case=nom] = 2            nominative subjects
    rule [] -0-> [kind=hyp, bslot=0] {dir=left, dist=1} = 1
    rule [case=?c] -*-> [case=?c] = 0.5         agreement
    rule [word=every] -1-> [word=a] = 0.5       every takes scope over a
    rule [] -*-> [] = -dist                     shorter arcs are better
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from typing import Optional, Protocol

from .lexicon import SyntaxErr, parse_features, show_features
from .nodes import Node


class Scorer(Protocol):
    def prepare(self, nodes: list[Node]) -> None: ...
    def arc(self, head: Node, slot: int, dep: Node, nodes: list[Node]) -> float: ...


def arc_features(head: Node, dep: Node) -> dict:
    d = dep.position - head.position
    return {"dir": "left" if d < 0 else "right" if d > 0 else "same", "dist": str(abs(d))}


def _match(pattern: tuple, feats: dict, env: dict) -> bool:
    for k, v in pattern:
        if k not in feats:
            return False
        if v.startswith("?"):
            if env.setdefault(v, feats[k]) != feats[k]:
                return False
        elif feats[k] != v:
            return False
    return True


@dataclass(frozen=True)
class Rule:
    head: tuple
    slot: Optional[int]
    dep: tuple
    arc: tuple
    weight: "Weight"

    def value(self, head: Node, dep: Node) -> float:
        return self.weight.value(arc_features(head, dep))

    def fires(self, head: Node, slot: int, dep: Node) -> bool:
        if self.slot is not None and self.slot != slot:
            return False
        env = {}
        return (_match(self.head, head.features, env) and _match(self.dep, dep.features, env)
                and _match(self.arc, arc_features(head, dep), env))

    def __str__(self):
        arc = " {" + show_features(dict(self.arc))[1:-1] + "}" if self.arc else ""
        slot = "*" if self.slot is None else self.slot
        return (f"rule [{show_features(dict(self.head))[1:-1]}] -{slot}-> "
                f"[{show_features(dict(self.dep))[1:-1]}]{arc} = {self.weight}")


_RULE = re.compile(r"rule\s*\[([^\]]*)\]\s*-\s*(\d+|\*)\s*->\s*\[([^\]]*)\]\s*"
                   r"(?:\{([^}]*)\})?\s*=\s*(.+)", re.S)


def parse_rule(src: str) -> Rule:
    m = _RULE.fullmatch(src.strip())
    if not m:
        raise SyntaxErr(f"expected 'rule [HEAD] -SLOT-> [DEP] {{ARC}} = WEIGHT', got {src.strip()!r}")
    head, slot, dep, arc, w = m.groups()
    return Rule(tuple(parse_features(head).items()), None if slot == "*" else int(slot),
                tuple(parse_features(dep).items()), tuple(parse_features(arc or "").items()),
                Weight.parse(w))


_FUNCS = {"log": math.log, "sqrt": math.sqrt, "exp": math.exp, "abs": abs,
          "min": min, "max": max}
_VARS = {"dist"}
_OPS = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
        ast.Pow, ast.USub, ast.UAdd, ast.Constant, ast.Name, ast.Load, ast.Call)


@dataclass(frozen=True)
class Weight:
    """A rule's weight: a number, or an arithmetic expression over the arc's
    numeric features (dist), e.g.  -dist,  -0.5 * dist,  -log(dist),
    1 / dist.  Operators + - * / **, functions log sqrt exp abs min max."""
    src: str
    code: object = None

    @staticmethod
    def parse(src: str) -> "Weight":
        src = src.strip()
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError:
            raise SyntaxErr(f"bad weight {src!r}") from None
        for n in ast.walk(tree):
            ok = isinstance(n, _OPS)
            if isinstance(n, ast.Constant):
                ok = isinstance(n.value, (int, float))
            elif isinstance(n, ast.Name):
                ok = n.id in _VARS or n.id in _FUNCS
            elif isinstance(n, ast.Call):
                ok = isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords
            if not ok:
                raise SyntaxErr(f"bad weight {src!r}: only numbers, dist, + - * / ** "
                                f"and {', '.join(_FUNCS)} are allowed")
        return Weight(src, compile(tree, "<weight>", "eval"))

    def value(self, arc: dict) -> float:
        env = {**_FUNCS, **{k: float(arc[k]) for k in _VARS}}
        try:
            return float(eval(self.code, {"__builtins__": {}}, env))
        except (ArithmeticError, ValueError):
            return float("-inf")       # e.g. log(0): the arc is excluded

    def __str__(self):
        return self.src


class RuleScorer:
    def __init__(self, rules=()):
        self.rules: list[Rule] = list(rules)

    def add(self, rule: Rule):
        self.rules.append(rule)

    def prepare(self, nodes):
        pass

    def arc(self, head, slot, dep, nodes=()) -> float:
        return sum(r.value(head, dep) for r in self.rules if r.fires(head, slot, dep))

    def fired(self, head, slot, dep) -> list[Rule]:
        return [r for r in self.rules if r.fires(head, slot, dep)]

"""drterm, the REPL of usem: a lexicon, toy scoring rules and a model, by hand.

    python -m usem [FILE ...]

Statements (separated by ';', '#' starts a comment):

    entry every[pos=DET] : (e -> t) -> (e -> t) -> t = (lambda (P Q) ...)
    define mod = (lambda (M P x) merge (P x) (M x))    a function, for the entries
    rule [pos=V] -0-> [case=nom] = 2
    define student = {"john", "mary"}          any slc statement: the model

Sentences are lists of tokens with features: every[case=nom] student read.
"""
from __future__ import annotations

import argparse
import itertools
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

from slc.evaluator import evaluate, EvalError
from slc.env import UnboundVariable
from slc.normalize import free_vars
from slc.parser import ParseError, parse_program
from slc.repl import Session as SlcSession, STYLE, is_complete
from slc.syntax import Lam
from slc.values import BoolVal

from .chart import NoParse, analyse, count, lookup, node_choices
from .ftypes import Atom, TypeSyntaxError
from .drs import Box, DRSError, canonical, is_drs, is_true, show_box, show_linear, to_box
from .discourse import ResolutionError, Unit, merge, read_unit
from .logic import show_logic
from .lexicon import ManualLexicon, SyntaxErr, parse_entry, parse_tokens, show_features
from .scoring import RuleScorer, parse_rule
from .search import search

MAX_SCAN = 300            # readings looked at to find one with a new box
TELL = 5                  # readings that :tell tries in the context, at least
HISTORY_FILE = Path(os.path.expanduser("~/.usem_history"))

HELP = """\
Statements (separate them with ';'; '#' starts a comment)
  entry FORM[FEATS] : TYPE = MEANING   a lexical entry; MEANING is an slc term
      entry every[pos=DET] : (e -> t) -> (e -> t) -> t =
            (lambda (P Q) forall (lambda (x) implies (P x) (Q x)))
  rule [HEAD] -SLOT-> [DEP] {ARC} = W  a scoring rule: W is added to every arc
                                       HEAD -SLOT-> DEP that matches
      rule [pos=V] -0-> [case=nom] = 2       SLOT may be *; {ARC} is optional:
      rule [] -0-> [kind=hyp, bslot=0] {dir=left, dist=1} = 1
      rule [case=?c] -*-> [case=?c] = 0.5    ?c is a variable
      rule [] -*-> [] = -dist                W may be an expression over dist:
                                             + - * / ** log sqrt exp abs min max
  axiom ATOM                           the goal type, as :axiom (axiom d for DRSs)
  define NAME = TERM                   the model (any slc statement or term)
                                       a function (a lambda) is unfolded in the
                                       meanings of the entries that follow
Node features (for rules)
  words: id, kind=word, word, lemma, i, + token and entry features
  hypotheses: id, kind=hyp, binder (its word), bslot, i (binder's position),
              + the binder's other features
  arcs: dir = left | right | same (side of the dependent), dist
Sentences: tokens with optional features, e.g.  every[case=nom] student read
Commands
  :parse SENTENCE      the best reading, with its score and its meaning
  :next                the next best reading of the same sentence
  :nodes SENTENCE      the nodes: words and the hypothesis store
  :chart SENTENCE      all the chart items and hyperedges, with arc scores and the
                       number of readings (slow on long sentences: Ctrl-C stops)
  :lexicon  :rules     list entries / rules;  :clear lexicon|rules|all
  :axiom [ATOM]        the goal type (t; d for DRSs)
Discourse (DRS readings; pronouns name their antecedent: it[coref=1.4] is
node 4 of unit π1, it[coref=.4] node 4 of the same sentence; so may definites
and names, the[coref=1.4] donkey, which are accommodated otherwise)
  :parse SENTENCE      also stores the best DRS reading as a unit πn
  :units [pi1 ...]     the units (all, or the ones named; ctx is the context
                       built by :tell), with their boxes
  :units clear         remove all units, the context included
  :merge (pi1, pi2)    a new unit π1 ⊕ π2; pronouns of π2 may refer into π1
  :tell SENTENCE       store the sentence as a unit and merge it into the
                       context: the best of its first readings (5, or k if it is
                       higher) that makes the context true, else the best one
  :set k N             how many readings :parse shows (1)
  :set output both | normal | eval    terms and truth values (both),
                                      terms only, or truth values only
  :set notation slc | logic    terms as slc terms, or as ∀x1.(P(x1) → Q(x1))
  :set drs box | linear | term    DRS readings as boxes, on one line,
                                   or as the λ-term
  :set arcs off | on | why     the arcs of each reading; why adds each
                               arc's score and the rules that fired
  :env  :domain  :type TERM            as in slc
  :load FILE  :reset  :help  :quit"""


def split_statements(src: str) -> list[str]:
    """Split on ';' outside brackets and strings, after removing comments."""
    out, cur, depth, in_str, comment = [], [], 0, False, False
    for ch in src:
        if comment:
            if ch == "\n":
                comment = False
                cur.append(ch)
            continue
        if in_str:
            in_str = ch != '"'
        elif ch == '"':
            in_str = True
        elif ch == "#":
            comment = True
            continue
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == ";" and depth == 0:
            out.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    out.append("".join(cur))
    return [s.strip() for s in out if s.strip()]


def _idx(ids) -> str:
    key = lambda i: (i.startswith("h"), int(i.lstrip("h")))
    return "{" + ",".join(sorted(ids, key=key)) + "}"


def _annotated(term) -> bool:
    """Do the parameters of the lambda all have a type?"""
    while isinstance(term, Lam):
        if term.param_type is None:
            return False
        term = term.body
    return True


class Readings:
    """The readings of a sentence as pairs (reading, unit), best first and on
    demand. The unit is the reading as a box, with the anaphora inside the sentence
    resolved, or None if the reading is not a DRS. Readings with an antecedent that is
    not accessible, or with the same box as a better one, are left out."""

    def __init__(self, search, label: str, source: str, n_metas: int):
        self.search, self.label, self.source, self.n_metas = search, label, source, n_metas
        self.seen = set()
        self.tried = self.shown = 0
        self.dropped = self.same = 0
        self.over = False                      # is there no reading left?
        self.error = None

    def __iter__(self):
        return self

    def __next__(self):
        """The next pair. Stops at the end, or after MAX_SCAN readings without a
        new box; in the second case, `over` is False and the next call goes on."""
        same = 0
        while not (self.seen and same >= MAX_SCAN):
            r = self.search.reading(self.tried)
            if r is None:
                self.over = True
                if self.error and not self.shown:
                    raise self.error
                break
            self.tried += 1
            unit = None
            if is_drs(r.term):
                metas = (f"?p{i}" for i in itertools.count(self.n_metas + 1))
                try:
                    unit = read_unit(r, self.label, metas, self.source)
                except ResolutionError as e:
                    self.dropped, self.error = self.dropped + 1, self.error or e
                    continue
                key = canonical(unit.box)
                if key in self.seen:
                    self.same, same = self.same + 1, same + 1
                    continue
                self.seen.add(key)
            self.shown += 1
            return r, unit
        raise StopIteration

    def left_out(self) -> tuple[int, int]:
        """The numbers of readings dropped and skipped since the last call."""
        n = self.dropped, self.same
        self.dropped = self.same = 0
        return n


class Session:
    def __init__(self):
        self.reset()

    def reset(self):
        self.slc = SlcSession()
        self.lexicon = ManualLexicon()
        self.scorer = RuleScorer()
        self.axiom = Atom("t")
        self.settings = {"k": "1", "output": "both", "notation": "slc", "drs": "box", "arcs": "off"}
        self.clear_discourse()

    def clear_discourse(self):
        self.units = {}                                # "1" -> Unit
        self.context = Unit("ctx", Box(), source="context")
        self.told = []
        self.n_metas = 0                               # ?p1, ?p2, ... used so far
        self.last = None                               # the readings of the last :parse

    prompt = "drterm> "

    # ------------------------------------------------------------ input

    def handle(self, text: str) -> list[tuple[str, str]]:
        text = text.strip()
        if not text:
            return []
        if text.startswith(":"):
            return self.command(text)
        out = []
        for stmt in split_statements(text):
            out += self.statement(stmt)
        return out

    def statement(self, stmt: str):
        head = stmt.split(None, 1)[0]
        try:
            if head == "entry":
                e = self._expand(parse_entry(stmt))
                self.lexicon.add(e)
                return [("class:keyword", "entry "), ("class:defined", e.form),
                        ("class:info", show_features(e.feats)), ("class:punct", " : "),
                        ("class:type", str(e.type)), ("", "\n")]
            if head == "axiom":
                arg = stmt.split(None, 1)[1].strip() if len(stmt.split(None, 1)) > 1 else ""
                if not arg.isidentifier():
                    return [("class:error", "error: usage: axiom ATOM, e.g. axiom d\n")]
                self.axiom = Atom(arg)
                return [("class:info", f"axiom = {self.axiom}\n")]
            if head == "rule":
                r = parse_rule(stmt)
                self.scorer.add(r)
                return [("class:keyword", "rule "), ("", str(r)[5:]), ("", "\n")]
        except (SyntaxErr, TypeSyntaxError) as e:
            return [("class:error", f"error: {e}\n")]
        if head == "define":
            return self._define(stmt)
        return self.slc.handle(stmt)

    def _define(self, stmt: str):
        """A definition of the model. Like the meaning of an entry, a lambda
        without type annotations is taken as it is, not type-checked."""
        try:
            defs = parse_program(stmt).defs
        except ParseError:
            defs = ()                              # slc reports the error
        typed = self.slc.typed
        if len(defs) == 1 and isinstance(defs[0].value, Lam) and not _annotated(defs[0].value):
            self.slc.typed = False
        try:
            return self.slc.handle(stmt)
        finally:
            self.slc.typed = typed

    def _expand(self, entry):
        """The entry with the functions defined by a lambda unfolded in its
        meaning: the parser and the boxes only see their bodies."""
        if not free_vars(entry.term) & self.slc.lambdas.keys():
            return entry
        return replace(entry, term=self.slc._unfold(entry.term))

    # ------------------------------------------------------------ sentences

    def _search(self, sentence: str, label: str):
        """The readings of a sentence, best first, on demand."""
        try:
            tokens = parse_tokens(sentence)
            return Readings(search(tokens, self.lexicon, self.scorer, self.axiom),
                            label, sentence, self.n_metas), None
        except (NoParse, SyntaxErr) as e:
            return None, [("class:error", f"no parse: {e}\n")]

    def _analyse(self, sentence: str, prune: bool = False):
        """The complete forests of a sentence."""
        try:
            return analyse(parse_tokens(sentence), self.lexicon, self.scorer, self.axiom,
                           prune), None
        except (NoParse, SyntaxErr) as e:
            return None, [("class:error", f"no parse: {e}\n")]

    def parse(self, sentence: str):
        self.last = None
        label = self._next_label()
        found, err = self._search(sentence, label)
        if err:
            return err
        k = int(self.settings["k"])
        try:
            readings = list(itertools.islice(found, k))
        except DRSError as e:
            return [("class:error", f"{e}\n")]
        self.last = found
        n, items = len(readings), f"({found.search.size} items)"
        if n < k and found.over:
            head = f"{n} reading{'s' * (n != 1)} {items}:"
        else:
            head = (f"the {n} best readings" if n > 1 else "the best reading") + f" {items}:"
        out = [("class:info", head + "\n")] + self._left_out(found)
        for i, (r, u) in enumerate(readings, 1):
            out += self._reading(i, r, u)
        if readings and readings[0][1]:
            self._store(readings[0][1])
            out += [("class:info", f"stored the best reading as π{label}\n")]
        return out

    def next(self):
        """The next reading of the last sentence parsed."""
        if self.last is None:
            return [("class:error", "no sentence: :parse one first\n")]
        found, self.last = self.last, None             # lost if we are interrupted
        n = found.shown + 1
        try:
            r, u = next(found, (None, None))
        except DRSError as e:
            return [("class:error", f"{e}\n")]
        self.last = found
        out = self._left_out(found)
        if r is None:
            return out + [("class:info", "no more readings\n" if found.over else
                           f"no new box in the next {MAX_SCAN} readings (:next to go on)\n")]
        return out + self._reading(n, r, u)

    def _reading(self, n: int, r, u):
        return ([("class:info", f"{n}. "), ("class:number", f"{r.score:g}"), ("", "  ")]
                + self._meaning(r.term, u) + self._arcs(r))

    def _left_out(self, found):
        """The readings not shown since the last call."""
        dropped, same = found.left_out()
        out = []
        if dropped:
            out += [("class:info", f"({dropped} reading{'s' * (dropped != 1)} dropped: "
                                   "an antecedent is not accessible)\n")]
        if same:
            out += [("class:info", f"({same} reading{'s' * (same != 1)} skipped: "
                                   "same box as a better one)\n")]
        return out

    def _next_label(self) -> str:
        return str(len(self.units) + 1)

    def _store(self, unit: Unit):
        self.units[unit.label] = unit
        self.n_metas += len(unit.metas)

    def _meaning(self, term, unit=None):
        """A reading's meaning and/or truth value, ending with a newline. A DRS
        term is read off as a box, shown unless `:set drs term`, and checked in
        the model; `unit` is the unit (or
        box) already read off, if any. An open unit is not evaluated."""
        mode, drs = self.settings["output"], self.settings["drs"]
        box = unit.box if isinstance(unit, Unit) else unit
        is_open = isinstance(unit, Unit) and unit.is_open
        if box is None and is_drs(term):
            try:
                box = to_box(term)
            except DRSError as e:
                return [("class:error", f"{e}\n")]
        shown, below = [], []
        if mode in ("normal", "both"):
            if box is None or (drs == "term" and term is not None):
                shown = [("", show_logic(term) if self.settings["notation"] == "logic" else str(term))]
            elif drs == "linear":
                shown = [("", show_linear(box))]
            else:
                below = [("", "   " + line + "\n") for line in show_box(box)]
        if mode in ("eval", "both") and is_open:
            shown += [("class:info", ("  " if shown else "") + f"(open: {unit.show_pending()})")]
        elif mode in ("eval", "both"):
            try:
                v = (evaluate(term, self.slc.env) if box is None
                     else BoolVal(is_true(box, self.slc.env)))
                shown += [("", "  = " if shown else "= "), ("class:bool", str(v))]
            except (EvalError, UnboundVariable) as e:
                shown += [("class:error", f"  (cannot evaluate: {e})")]
        return shown + [("", "\n")] + below

    # ------------------------------------------------------------ discourse

    def tell(self, sentence: str):
        """Store the sentence as a unit πn and merge it into the context. Among
        first readings, take the best one whose merge with the context is
        true, else the best one that can be merged."""
        label = self._next_label()
        found, err = self._search(sentence, label)
        if err:
            return err
        chosen, first_err = None, None
        try:
            for r, u in itertools.islice(found, max(TELL, int(self.settings["k"]))):
                if u is None:
                    return [("class:error", "the best reading is not a DRS: use an entry set "
                                            "over d and the axiom d\n")]
                try:
                    ctx = merge(self.context, u, "ctx", "context")
                except ResolutionError as e:
                    first_err = first_err or e
                    continue
                if chosen is None:
                    chosen = (u, ctx)
                if self._truth(ctx) is True:
                    chosen = (u, ctx)
                    break
        except DRSError as e:
            return [("class:error", f"{e}\n")]
        if chosen is None:
            return [("class:error", f"cannot merge into the context: {first_err}\n")]
        self._store(chosen[0])
        self.context = chosen[1]
        self.told.append(sentence)
        return [("class:info", f"stored as π{label}\n")] + self.show_context()

    def _truth(self, unit: Unit):
        if unit.is_open:
            return None
        try:
            return is_true(unit.box, self.slc.env)
        except (EvalError, UnboundVariable):
            return None

    def show_context(self):
        n = len(self.told)
        out = [("class:defined", "πctx  "),
               ("class:info", f"context: {n} sentence{'s' * (n != 1)}  ")]
        return out + self._meaning(None, self.context)

    def show_units(self, arg: str = ""):
        if arg.strip() == "clear":
            self.clear_discourse()
            return [("class:info", "units and context cleared (numbering restarts at π1)\n")]
        labels = re.findall(r"(?:pi|π)?\s*(\d+|ctx)", arg)
        if not labels and not self.units:
            return [("class:info", "no units: :parse or :tell a sentence over d\n")]
        if not labels:
            shown = list(self.units.values()) + ([self.context] if self.told else [])
        else:
            shown = []
            for l in labels:
                u = self.context if l == "ctx" else self.units.get(l)
                if u is None:
                    return [("class:error", f"no unit π{l} (see :units)\n")]
                shown.append(u)
        out = []
        for u in shown:
            if u is self.context:
                out += self.show_context()
                continue
            out += [("class:defined", f"π{u.label}  "), ("class:info", f"{u.source}  ")]
            out += self._meaning(None, u)
        return out

    def merge_units(self, arg: str):
        labels = re.findall(r"(?:pi|π)?\s*(\d+|ctx)", arg)
        if len(labels) != 2:
            return [("class:error", "usage: :merge (pi1, pi2)\n")]
        units = []
        for l in labels:
            u = self.context if l == "ctx" else self.units.get(l)
            if u is None:
                return [("class:error", f"no unit π{l} (see :units)\n")]
            units.append(u)
        label = self._next_label()
        try:
            u = merge(units[0], units[1], label)
        except ResolutionError as e:
            return [("class:error", f"cannot merge: {e}\n")]
        self.units[label] = u
        return [("class:defined", f"π{label}  "), ("class:info", f"{u.source}  ")] + self._meaning(None, u)

    def _arcs(self, r):
        node = {n.id: n for n in r.nodes}
        order = lambda a: (node[a[0]].kind == "hyp", node[a[0]].position, a[0], a[1])
        arcs = sorted(r.arcs, key=order)
        if self.settings["arcs"] == "off":
            return []
        if self.settings["arcs"] == "on":
            return [("class:info", "   " + ", ".join(f"{node[h]} -{j}-> {node[d]}"
                                                     for h, j, d, _ in arcs) + "\n")]
        out = []
        for h, j, d, s in arcs:
            fired = self.scorer.fired(node[h], j, node[d])
            why = "; ".join(str(x)[5:] for x in fired)
            out += [("class:info", f"   {node[h]} -{j}-> {node[d]}  "), ("class:number", f"{s:g}"),
                    ("class:info", f"  {why}" if why else ""), ("", "\n")]
        return out

    def nodes(self, sentence: str):
        try:
            tokens = parse_tokens(sentence)
            choices = list(node_choices(lookup(tokens, self.lexicon), tokens, self.axiom))
        except (NoParse, SyntaxErr) as e:
            return [("class:error", f"no parse: {e}\n")]
        if not choices:                                # the message says why
            return self._search(sentence, "")[1]
        out = []
        for c, nodes in enumerate(choices, 1):
            if len(choices) > 1:
                out += [("class:info", f"-- choice of entries {c}\n")]
            for n in nodes:
                if n.kind == "hyp" and n is next(m for m in nodes if m.kind == "hyp"):
                    out += [("class:info", "   hypothesis store\n")]
                where = (f"{n.label}" if n.kind == "word"
                         else f"x{n.id[1:]}, slot {n.bslot} of {n.binder}")
                feats = {k: v for k, v in n.features.items() if k not in ("id", "kind")}
                out += [("class:defined", f"{n.id:>4} "), ("", f"{where:<22}"),
                        ("class:type", f"{str(n.ctype):<28}"),
                        ("class:info", show_features(feats)), ("", "\n")]
        return out

    def chart(self, sentence: str):
        an, err = self._analyse(sentence)
        if err:
            return err
        out = []
        for c, f in enumerate(an.forests, 1):
            if len(an.forests) > 1:
                out += [("class:info", f"-- choice of entries {c}\n")]
            name, node = f.number(), f.node
            out += [("class:info", f"{len(f.items)} items, goals: "
                                   + (", ".join(f"{name[g]} ({count(f, g)} derivations)"
                                                for g in f.goals) or "none") + "\n")]
            for it in f.items:
                mark = "*" if it in f.goals else " "
                out += [("class:defined", f"{name[it]:>4}{mark} "), ("", f"head {it.head:<4}"),
                        ("", f"{_idx(it.idx):<30}"), ("class:type", str(it.ctype)), ("", "\n")]
            out += [("class:info", "hyperedges\n")]
            for it, edges in f.items.items():
                for e in edges:
                    if e.lexical:
                        continue
                    arc = f"{node[e.fun.head]} -{e.slot}-> {node[e.arg.head]}"
                    out += [("", f"{name[it]:>4} -> {name[e.fun]} . {name[e.arg]}".ljust(22)),
                            ("class:info", arc.ljust(26)), ("class:number", f"{e.score:g}"),
                            ("", "\n")]
        return out

    # ------------------------------------------------------------ commands

    def command(self, text: str):
        cmd, _, arg = text.partition(" ")
        arg = arg.strip()
        if cmd == ":help":
            return [("", HELP + "\n")]
        if cmd == ":parse":
            return self.parse(arg)
        if cmd == ":next":
            return self.next()
        if cmd == ":nodes":
            return self.nodes(arg)
        if cmd == ":chart":
            return self.chart(arg)
        if cmd == ":lexicon":
            if not self.lexicon.entries:
                return [("class:info", "the lexicon is empty: add entries with 'entry'\n")]
            return [("", f"{e}\n") for e in self.lexicon]
        if cmd == ":rules":
            if not self.scorer.rules:
                return [("class:info", "no rules: every arc scores 0\n")]
            return [("", f"{r}\n") for r in self.scorer.rules]
        if cmd == ":clear":
            if arg in ("lexicon", "all"):
                self.lexicon = ManualLexicon()
            if arg in ("rules", "all"):
                self.scorer = RuleScorer()
            if arg not in ("lexicon", "rules", "all"):
                return [("class:error", "usage: :clear lexicon | rules | all\n")]
            return [("class:info", f"cleared {arg}\n")]
        if cmd == ":axiom":
            if arg:
                if not arg.isidentifier():
                    return [("class:error", "the axiom must be an atom, e.g. t\n")]
                self.axiom = Atom(arg)
            return [("class:info", f"axiom = {self.axiom}\n")]
        if cmd == ":set":
            return self.set(arg)
        if cmd == ":tell":
            return self.tell(arg)
        if cmd == ":units":
            return self.show_units(arg)
        if cmd == ":merge":
            return self.merge_units(arg)
        if cmd == ":reset":
            self.reset()
            return [("class:info", "lexicon, rules, model, units and context cleared\n")]
        if cmd == ":load":
            return self.load(arg)
        if cmd in (":quit", ":q"):
            raise EOFError
        if cmd in (":env", ":domain", ":type"):
            return self.slc.handle(text)
        return [("class:error", f"unknown command {cmd} (try :help)\n")]

    def set(self, arg: str):
        parts = arg.split()
        choices = {"k": None, "output": ("both", "normal", "eval"), "notation": ("slc", "logic"),
                   "drs": ("box", "linear", "term"), "arcs": ("off", "on", "why")}
        if not parts:
            return [("", "  ".join(f"{k} = {v}" for k, v in self.settings.items()) + "\n")]
        ok = len(parts) == 2 and parts[0] in choices and (
            parts[1].isdigit() and int(parts[1]) > 0 if parts[0] == "k" else parts[1] in choices[parts[0]])
        if not ok:
            return [("class:error", "usage: :set k N | output both|normal|eval | notation slc|logic"
                                    " | drs box|linear|term | arcs off|on|why\n")]
        self.settings[parts[0]] = parts[1]
        return [("class:info", f"{parts[0]} = {parts[1]}\n")]

    def load(self, arg: str):
        path = Path(os.path.expanduser(arg))
        try:
            src = path.read_text(encoding="utf-8")
        except OSError as e:
            return [("class:error", f"cannot read {arg or 'file'}: {e.strerror}\n")]
        out = self.handle(src)
        errors = [o for o in out if o[0] == "class:error"]
        n_e, n_r = len(self.lexicon.entries), len(self.scorer.rules)
        return errors + [("class:info", f"loaded {path.name}: {n_e} entries, {n_r} rules\n")]


# ---------------------------------------------------------------- terminal

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m usem", description="drterm, the REPL of usem.")
    ap.add_argument("files", nargs="*", help="files of statements to load first")
    args = ap.parse_args(argv)
    session = Session()
    startup = []
    for f in args.files:
        startup += session.load(f)
    if not sys.stdin.isatty():
        return plain_main(session, startup, echo=True)
    try:
        from prompt_toolkit import PromptSession, print_formatted_text
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style
    except ImportError:
        return plain_main(session, startup)

    keys = KeyBindings()

    @keys.add("enter")
    def _(event):
        buf = event.current_buffer
        if is_complete(buf.text):
            buf.validate_and_handle()
        else:
            buf.insert_text("\n")

    @keys.add("escape", "enter")
    def _(event):
        event.current_buffer.validate_and_handle()

    style = Style.from_dict(STYLE)
    prompt = PromptSession(message=[("class:prompt", session.prompt)], multiline=True,
                           key_bindings=keys, history=FileHistory(str(HISTORY_FILE)),
                           style=style,
                           prompt_continuation=lambda w, l, s: [("class:info", ".. ".rjust(w))])
    show = lambda out: print_formatted_text(FormattedText(out), style=style, end="")
    show(startup + [("class:info", "drterm, the REPL of usem. :help for help, Ctrl-D to quit.\n")])
    while True:
        try:
            text = prompt.prompt()
        except KeyboardInterrupt:
            continue
        except EOFError:
            return
        try:
            show(session.handle(text))
        except KeyboardInterrupt:
            show([("class:error", "interrupted\n")])
        except EOFError:
            return


def plain_main(session, startup, echo=False):
    """Without prompt_toolkit, or when reading a script from stdin (then each
    input is echoed after the prompt)."""
    print("".join(p for _, p in startup) + "drterm, the REPL of usem. :help for help, Ctrl-D to quit.")
    while True:
        try:
            text = input("" if echo else session.prompt)
            while not is_complete(text):
                text += "\n" + input("" if echo else ".. ")
            if echo and text.strip():
                print(session.prompt + text)
            try:
                print("".join(p for _, p in session.handle(text)), end="")
            except KeyboardInterrupt:
                print("interrupted")
        except EOFError:
            print()
            return

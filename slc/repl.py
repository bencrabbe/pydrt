"""An interactive REPL for slc, built on prompt_toolkit.

    python -m slc

Features
  * history, kept across sessions in ~/.slc_history (Up/Down, Ctrl-R to search)
  * syntax highlighting as you type: keywords, literals, entities, types,
    built-ins and your own definitions each get a colour; an unmatched
    closing bracket is shown in red
  * the bracket matching the one under the cursor is highlighted
  * multi-line input: Enter only runs the input once brackets and quotes are
    closed; otherwise it starts a new line (Esc then Enter always runs it)
  * Tab completes keywords, types, built-ins and defined names
  * two modes: typed (the default) checks every input with the type checker
    before running it, so every lambda needs annotations; untyped runs
    anything. Switch with :typed and :untyped.
  * commands:  :help  :type  :typed  :untyped  :env  :load FILE  :reset  :quit
  * the grammar's axiom (start symbol) is S unless set with :axiom or
    --axiom; `:axiom *` (or --any-axiom) accepts any category, for debugging

    python -m slc --axiom NP
    python -m slc --any-axiom

If prompt_toolkit is not installed, a plain input() loop is used instead.
"""
from __future__ import annotations

import argparse
import os
import re
from typing import Optional
from pathlib import Path

from .parser import parse_program, parse_category, ParseError
from .evaluator import execute, EvalError, PRELUDE, MODEL_NAME, make_prelude
from .typechecker import check_program, typeof, check_word, TypeCheckError, PRELUDE_TYPES
from .syntax import Word, CategoryType, Category
from .typechecker import CATEGORIES
from .lexicon import LEXICON_NAME
from .grammar import (parse_sentence, SentenceParseError, GOAL_CATEGORY, ANY_AXIOM,
                      category_atoms, lexicon_atoms)
from .normalize import NormalizationError, normalize, subst, free_vars
from .env import UnboundVariable
from .values import IntVal, BoolVal, EntVal, FunVal, Closure
from .syntax import Define, Lam

HISTORY_FILE = Path(os.path.expanduser("~/.slc_history"))

KEYWORDS = {"lambda", "λ", "define", "word", "category", "let", "in", "if", "then", "else"}
BOOLEANS = {"true", "false"}
TYPE_WORDS = {"Int", "Bool", "Entity", "e", "t"}
BUILTINS = {name for name, _ in PRELUDE.items() if name != MODEL_NAME}
COMMANDS = [":help", ":parse", ":lexicon", ":axiom", ":set", ":type", ":typed", ":untyped", ":env",
            ":domain", ":load", ":reset", ":quit"]

HELP = """\
Terms
  (lambda (x y) body)          abstraction; also (λ (x:e) body), (lambda (P:e -> t) …)
  f x y                        application
  let x = e in body            local definition: x is bound in body only
  if c then a else b           conditional (c must be a Bool)
  1 + 2 * 3   x == y   x < y   arithmetic and comparisons
  "john"                       an entity constant
  {"john", "mary"}             a predicate of type e -> t
  {("john", "mary")}           a relation of type e -> e -> t
  and  or  not  implies        built-in connectives (implies p q: if p then q)
  exists P   forall P          quantifiers over the domain, P : e -> t,
                               e.g. exists (lambda (x:e) and (sleeps x) (snores x))
  iota P                       the unique entity satisfying P (definite
                               descriptions), P : e -> t; an error if there
                               is no such entity or more than one
Definitions
  define x = e                 binds x for the rest of the session
  define a = 1; define b = 2   several definitions on one line
  # …                          a comment, up to the end of the line
Lexicon and sentences
  word john : NP = "john"      a lexical entry: word, AB category, meaning
  word loves : (S\\NP)/NP = (lambda (y:e x:e) loves x y)
  category NP : e              optional: check words whose category uses NP
  :parse SENTENCE              parse with the lexicon; show each reading
  :lexicon                     list the lexical entries
  :axiom                       show the axiom (start symbol); S by default
  :axiom NP                    parse as NP instead: any category, e.g. S\\NP
  :axiom *                     debugging: accept any category that spans
                               the input, and show it with each reading
  :set grammar ab | types      AB categorial grammar (default) or type-driven
  :set output normal | eval    show the normal form (default) or the value
  :set labels off | on         plain brackets (default) or categories on each bracket
Commands
  :type TERM                   show the type of a term without running it
  :typed / :untyped            check types before running (default) / don't
  :domain                      the entities exists, forall and iota range over
  :env  :load FILE  :reset  :help  :quit
Keys
  Enter runs the input when its brackets are balanced, otherwise adds a line.
  Esc Enter always runs it.  Tab completes.  Up/Down and Ctrl-R: history."""


# ---------------------------------------------------------------- tokens

_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<comment>\#[^\n]*)
  | (?P<command>^:[a-z]*)
  | (?P<string>"[^"\n]*"?)
  | (?P<number>\d+)
  | (?P<arrow>->)
  | (?P<op>==|[+\-*<=;,.:/\\])
  | (?P<open>[({])
  | (?P<close>[)}])
  | (?P<word>λ|[A-Za-z_][A-Za-z0-9_']*)
  | (?P<other>.)
""", re.VERBOSE)

_PAIRS = {")": "(", "}": "{"}


def tokens(text: str):
    """Yield (kind, text) pairs, where kind is a style class.

    Keeps track of bracket nesting (to flag unmatched closing brackets) and
    of type annotations: after ':' the words Int, Bool, Entity, e, t and the
    arrow are types, until something that cannot be part of a type.
    """
    stack, in_type, type_depth = [], False, 0
    for m in _TOKEN.finditer(text):
        kind, tok = m.lastgroup, m.group()
        if kind == "ws":
            yield "", tok
            continue
        if kind == "comment":
            yield "comment", tok
            continue

        if in_type:
            if (kind == "word" and tok in TYPE_WORDS) or kind == "arrow":
                yield "type", tok
                continue
            if tok == "(":
                type_depth += 1
                stack.append(tok)
                yield "type", tok
                continue
            if tok == ")" and type_depth > 0:
                type_depth -= 1
                stack.pop()
                yield "type", tok
                continue
            in_type = False

        if kind == "op" and tok == ":":
            in_type, type_depth = True, 0
            yield "punct", tok
        elif kind == "open":
            stack.append(tok)
            yield "paren", tok
        elif kind == "close":
            if stack and stack[-1] == _PAIRS[tok]:
                stack.pop()
                yield "paren", tok
            else:
                yield "error", tok
        elif kind == "word":
            if tok in KEYWORDS:
                yield "keyword", tok
            elif tok in BOOLEANS:
                yield "bool", tok
            elif tok in BUILTINS:
                yield "builtin", tok
            else:
                yield "name", tok
        elif kind in ("string", "number", "command", "op", "arrow"):
            yield {"op": "punct", "arrow": "punct"}.get(kind, kind), tok
        else:
            yield "error", tok


def is_complete(text: str) -> bool:
    """True when brackets are balanced (or over-closed) and quotes closed, so
    that pressing Enter should run the input instead of adding a line."""
    depth = 0
    for kind, tok in tokens(text):
        if kind == "string" and (len(tok) < 2 or not tok.endswith('"')):
            return False                       # an unclosed quote
        if tok in "({" and kind in ("paren", "type"):
            depth += 1
        elif tok in ")}" and kind in ("paren", "type"):
            depth -= 1
    return depth <= 0


# ---------------------------------------------------------------- session

class Session:
    """The state of a REPL session: the environment and what it prints.

    `handle` takes one input and returns a list of (style, text) fragments,
    which keeps the logic testable without a terminal.
    """

    def __init__(self, axiom: Optional[Category] = GOAL_CATEGORY):
        self.env = make_prelude()     # names -> values
        self.tenv = PRELUDE_TYPES     # names -> types (None: defined untyped)
        self.typed = True
        self.settings = {"grammar": "ab", "output": "normal", "labels": "off"}
        self.axiom = axiom            # a category, or ANY_AXIOM (None): accept any
        # name -> normal form, for definitions that are functions written as
        # lambdas; used to show function results as terms, not closures
        self.lambdas: dict = {}

    @property
    def prompt(self) -> str:
        return "λ> " if self.typed else "λ (untyped)> "

    def user_names(self) -> list[str]:
        return [name for name, _ in self.env.items()
                if name not in BUILTINS and name != MODEL_NAME]

    def handle(self, text: str) -> list[tuple[str, str]]:
        text = text.strip()
        if not text:
            return []
        if text.startswith(":"):
            return self.command(text)
        return self.run(text)

    def run(self, src: str, evaluate: bool = True) -> list[tuple[str, str]]:
        try:
            program = parse_program(src)
            if self.typed or not evaluate:
                body_type, def_types, tenv = check_program(program, self.tenv)
                if not evaluate:
                    return [("class:type", str(body_type) if body_type else "no term"), ("", "\n")]
            else:
                body_type, def_types, tenv = self._try_types(program)
            value, self.env = execute(program, self.env)
            self.tenv = tenv
            self._record_word_types(def_types)
            for d in program.defs:
                if isinstance(d, Define):
                    self._record_lambda(d.name, d.value)
        except ParseError as e:
            return [("class:error", f"parse error: {e}\n")]
        except TypeCheckError as e:
            return [("class:error", f"type error: {e}\n")]
        except EvalError as e:
            return [("class:error", f"error: {e}\n")]
        except UnboundVariable as e:
            return [("class:error", f"error: unbound variable {e}\n")]
        out = []
        for d, t in def_types:
            if isinstance(d, CategoryType):
                out += [("class:keyword", "category "), ("class:type", d.name),
                        ("class:punct", " : "), ("class:type", str(d.type)), ("", "\n")]
            elif isinstance(d, Word):
                out += [("class:keyword", "word "), ("class:defined", d.word)]
                if d.category is not None:
                    out += [("class:punct", " : "), ("class:type", str(d.category))]
                out += ([("class:info", "  meaning")] + _typed(t) if t is not None
                        else [("class:info", " added")]) + [("", "\n")]
            else:
                out += [("class:defined", d.name)] + (_typed(t) or [("class:info", " defined")]) + [("", "\n")]
        if value is not None:
            shown = self._as_term(program.body, value)
            out += [(value_style(value), shown or str(value))] + _typed(body_type) + [("", "\n")]
        return out

    def _unfold(self, term):
        """term with the lambdas defined in the session substituted for
        their names, in β-normal form. Other names (relations, entities,
        built-ins) stay: they are the constants of the result."""
        for name in free_vars(term) & self.lambdas.keys():
            term = subst(term, name, self.lambdas[name])
        return normalize(term)

    def _record_lambda(self, name, term):
        try:
            nf = self._unfold(term)
        except NormalizationError:
            nf = None
        if isinstance(nf, Lam):
            self.lambdas[name] = nf
        else:
            self.lambdas.pop(name, None)   # redefined as something else

    def _as_term(self, term, value):
        """How to show a closure: as the β-normal form of the term that
        produced it, e.g. (lambda (x:Entity) man x) rather than the closure
        <closure (lambda (x) P x)>, whose P lives in its environment.
        None when the value is not a closure or there is no such form."""
        if not isinstance(value, Closure):
            return None
        try:
            nf = self._unfold(term)
        except NormalizationError:
            return None
        return str(nf) if isinstance(nf, Lam) else None

    def _try_types(self, program):
        """In untyped mode, still record the type of each definition that
        happens to type-check, so it stays usable after :typed."""
        tenv, def_types = dict(self.tenv), []
        for d in program.defs:
            if isinstance(d, CategoryType):
                tenv[CATEGORIES] = {**tenv.get(CATEGORIES, {}), d.name: d.type}
                def_types.append((d, d.type))
                continue
            try:
                t = check_word(d, tenv) if isinstance(d, Word) else typeof(d.value, tenv)
            except TypeCheckError:
                t = None
            if not isinstance(d, Word):
                tenv[d.name] = t
            def_types.append((d, t))
        body_type = None
        if program.body is not None:
            try:
                body_type = typeof(program.body, tenv)
            except TypeCheckError:
                pass
        return body_type, def_types, tenv

    def _record_word_types(self, def_types):
        """Give the new lexical entries the types the checker found."""
        lexicon = self.env.lookup(LEXICON_NAME)
        for d, t in def_types:
            if isinstance(d, Word):
                for entry in lexicon.lookup(d.word):
                    if entry.term is d.value:
                        entry.type = t

    def parse(self, sentence: str) -> list[tuple[str, str]]:
        lexicon = self.env.lookup(LEXICON_NAME)
        try:
            readings = parse_sentence(sentence, lexicon, self.settings["grammar"], self.tenv,
                                      labels=self.settings["labels"] == "on", axiom=self.axiom)
        except SentenceParseError as e:
            out = [("class:error", f"no parse: {e}\n")]
            unknown = self._unknown_atoms(self.axiom)
            if unknown:
                out += [("class:info", f"  (the axiom {self.axiom} uses {', '.join(unknown)}, "
                                       f"which no word of the lexicon has)\n")]
            return out
        out = []
        for n, r in enumerate(readings, 1):
            prefix = f"{n}. " if len(readings) > 1 else ""
            indent = " " * max(len(prefix), 2)
            out += [("class:info", prefix)]
            if self.axiom is ANY_AXIOM:     # show the root of each analysis
                root = r.category if r.category is not None else r.type
                out += [("class:type", str(root)), ("class:punct", ": ")]
            out += [("", r.tree), ("", "\n"), ("", indent)]
            try:
                if self.settings["output"] == "eval":
                    v = r.value(self.env)
                    out += [(value_style(v), str(v))] + _typed(r.type)
                else:
                    out += [("", str(r.normal_form()))] + _typed(r.type)
            except (EvalError, NormalizationError) as e:
                out += [("class:error", f"error: {e}")]
            out += [("", "\n")]
        return out

    def _unknown_atoms(self, axiom: Optional[Category]) -> list[str]:
        """The atoms of the axiom that are not nonterminals of the current
        lexicon (none when the lexicon has no categories yet)."""
        if axiom is ANY_AXIOM:
            return []
        known = lexicon_atoms(self.env.lookup(LEXICON_NAME))
        return sorted(category_atoms(axiom) - known) if known else []

    def set_axiom(self, arg: str) -> list[tuple[str, str]]:
        """:axiom (show it), :axiom CATEGORY (set it), :axiom * (accept any)."""
        arg = arg.strip()
        if not arg:
            shown = "* (any category)" if self.axiom is ANY_AXIOM else str(self.axiom)
            return [("class:info", f"axiom = {shown}\n")]
        if arg == "*":
            self.axiom = ANY_AXIOM
            return [("class:info", "axiom = * (any category): every analysis of the whole "
                                   "input is a reading\n")]
        try:
            axiom = parse_axiom(arg)
        except ValueError as e:
            return [("class:error", f"{e}\n")]
        self.axiom = axiom
        out = [("class:info", f"axiom = {axiom}\n")]
        unknown = self._unknown_atoms(axiom)
        if unknown:
            known = ", ".join(sorted(lexicon_atoms(self.env.lookup(LEXICON_NAME))))
            out += [("class:error", f"warning: {', '.join(unknown)} is not a category of the "
                                    f"lexicon (its categories are built from {known})\n")]
        return out

    def set(self, arg: str) -> list[tuple[str, str]]:
        parts = arg.split()
        if not parts:
            return [("", "  ".join(f"{k} = {v}" for k, v in self.settings.items()) + "\n")]
        if len(parts) != 2 or parts[0] not in SETTINGS or parts[1] not in SETTINGS[parts[0]]:
            choices = "; ".join(f"{k}: {' | '.join(v)}" for k, v in SETTINGS.items())
            return [("class:error", f"usage: :set SETTING VALUE  ({choices})\n")]
        self.settings[parts[0]] = parts[1]
        return [("class:info", f"{parts[0]} = {parts[1]}\n")]

    def command(self, text: str) -> list[tuple[str, str]]:
        cmd, _, arg = text.partition(" ")
        if cmd == ":help":
            return [("", HELP + "\n")]
        if cmd == ":env":
            names = list(reversed(self.user_names()))
            if not names:
                return [("class:info", "no definitions yet\n")]
            out = []
            for name in names:
                value = self.env.lookup(name)
                shown = str(self.lambdas[name]) if name in self.lambdas else str(value)
                out += ([("class:defined", name)] + _typed(self.tenv.get(name))
                        + [("", " = "), (value_style(value), shown), ("", "\n")])
            return out
        if cmd == ":parse":
            return self.parse(arg)
        if cmd == ":lexicon":
            entries = list(self.env.lookup(LEXICON_NAME))
            if not entries:
                return [("class:info", "the lexicon is empty: add entries with word\n")]
            out = []
            for e in entries:
                out += [("class:defined", e.word)]
                if e.category is not None:
                    out += [("class:punct", " : "), ("class:type", str(e.category))]
                out += [("", " = "), ("", str(e.term)), ("", "\n")]
            return out
        if cmd == ":set":
            return self.set(arg)
        if cmd == ":axiom":
            return self.set_axiom(arg)
        if cmd == ":typed":
            self.typed = True
            return [("class:info", "typed mode: inputs are type-checked before they run\n")]
        if cmd == ":untyped":
            self.typed = False
            return [("class:info", "untyped mode: inputs run without type checking\n")]
        if cmd == ":domain":
            entities = sorted(self.env.lookup(MODEL_NAME).entities)
            if not entities:
                return [("class:info", "the domain is empty: no entity has been mentioned yet\n")]
            return [("class:string", ", ".join(f'"{e}"' for e in entities)), ("", "\n")]
        if cmd == ":type":
            return self.run(arg, evaluate=False)
        if cmd == ":reset":
            self.env, self.tenv = make_prelude(), PRELUDE_TYPES
            self.lambdas = {}
            return [("class:info", "definitions cleared\n")]
        if cmd == ":load":
            path = Path(os.path.expanduser(arg.strip()))
            try:
                src = path.read_text(encoding="utf-8")
            except OSError as e:
                return [("class:error", f"cannot read {arg.strip() or 'file'}: {e.strerror}\n")]
            return self.run(src)
        if cmd in (":quit", ":q"):
            raise EOFError
        return [("class:error", f"unknown command {cmd} (try :help)\n")]


SETTINGS = {"grammar": ("ab", "types"), "output": ("normal", "eval"), "labels": ("off", "on")}


def parse_axiom(text: str) -> Category:
    """An axiom given by the user: an AB category such as NP or S\\NP.
    Raises ValueError with a readable message otherwise."""
    try:
        return parse_category(text.strip())
    except ParseError as e:
        raise ValueError(f"not a category: {text.strip()!r} ({e}); "
                         f"use e.g. S, NP or S\\NP, or * for any category") from None


def _typed(t) -> list[tuple[str, str]]:
    """' : T', or nothing when there is no type (untyped mode)."""
    return [("class:punct", " : "), ("class:type", str(t))] if t is not None else []


def value_style(value) -> str:
    if isinstance(value, IntVal):
        return "class:number"
    if isinstance(value, BoolVal):
        return "class:bool"
    if isinstance(value, EntVal):
        return "class:string"
    if isinstance(value, FunVal):
        return "class:function"
    return ""


# ---------------------------------------------------------------- terminal

STYLE = {
    "keyword": "#c678dd bold",
    "bool": "#d19a66",
    "number": "#d19a66",
    "string": "#98c379",
    "type": "#56b6c2 italic",
    "builtin": "#61afef",
    "defined": "#e5c07b",
    "name": "",
    "paren": "#abb2bf",
    "punct": "#abb2bf",
    "command": "#61afef bold",
    "error": "#e06c75 bold",
    "info": "#7f848e italic",
    "comment": "#7f848e italic",
    "function": "#61afef",
    "prompt": "#c678dd bold",
    "matching-bracket.cursor": "bg:#3e4451 #ffffff bold",
    "matching-bracket.other": "bg:#3e4451 #ffffff bold",
}


def banner(axiom: Optional[Category]) -> str:
    note = ""
    if axiom is ANY_AXIOM:
        note = " Axiom: * (any category)."
    elif axiom != GOAL_CATEGORY:
        note = f" Axiom: {axiom}."
    return f"slc REPL.{note} :help for help, Ctrl-D to quit."


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m slc", description="The slc REPL.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--axiom", metavar="CATEGORY", default=str(GOAL_CATEGORY),
                       help="the start symbol of the grammar, e.g. NP or S\\NP "
                            "(default: S); '*' accepts any category")
    group.add_argument("--any-axiom", action="store_true",
                       help="debugging: accept any category that spans the input")
    args = ap.parse_args(argv)
    if args.any_axiom or args.axiom.strip() == "*":
        args.axiom = ANY_AXIOM
    else:
        try:
            args.axiom = parse_axiom(args.axiom)
        except ValueError as e:
            ap.error(f"--axiom: {e}")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import prompt_toolkit  # noqa: F401
    except ImportError:
        print("(prompt_toolkit is not installed: pip install prompt_toolkit "
              "for history, colours and bracket matching)")
        return plain_main(axiom=args.axiom)
    return fancy_main(axiom=args.axiom)


def fancy_main(input=None, output=None, axiom: Optional[Category] = GOAL_CATEGORY):
    from prompt_toolkit import PromptSession, print_formatted_text
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.history import FileHistory, InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout.processors import HighlightMatchingBracketProcessor
    from prompt_toolkit.lexers import Lexer
    from prompt_toolkit.styles import Style

    session = Session(axiom=axiom)

    class SlcLexer(Lexer):
        def lex_document(self, document):
            # lex the whole input at once so brackets and types can span lines
            lines = [[]]
            defined = set(session.user_names())
            for kind, tok in tokens(document.text):
                if kind == "name" and tok in defined:
                    kind = "defined"
                style = f"class:{kind}" if kind else ""
                for i, piece in enumerate(tok.split("\n")):
                    if i:
                        lines.append([])
                    if piece:
                        lines[-1].append((style, piece))
            return lambda i: lines[i] if i < len(lines) else []

    class SlcCompleter(Completer):
        def get_completions(self, document, complete_event):
            word = document.get_word_before_cursor(pattern=re.compile(r"[:A-Za-z_][A-Za-z0-9_']*"))
            if not word:
                return
            if word.startswith(":"):
                candidates = COMMANDS
            else:
                candidates = sorted(set(session.user_names()) | BUILTINS
                                    | KEYWORDS - {"λ"} | BOOLEANS | TYPE_WORDS - {"e", "t"})
            for c in candidates:
                if c.startswith(word) and c != word:
                    yield Completion(c, start_position=-len(word))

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

    try:
        history = FileHistory(str(HISTORY_FILE))
    except OSError:
        history = InMemoryHistory()

    style = Style.from_dict(STYLE)
    prompt = PromptSession(
        message=lambda: [("class:prompt", session.prompt)],
        prompt_continuation=lambda width, line, soft: [("class:info", ".. ".rjust(width))],
        multiline=True,
        key_bindings=keys,
        lexer=SlcLexer(),
        completer=SlcCompleter(),
        complete_while_typing=False,
        history=history,
        style=style,
        input_processors=[HighlightMatchingBracketProcessor(chars="(){}")],
        input=input,
        output=output,
    )

    print_formatted_text(FormattedText([("class:info", banner(axiom))]),
                         style=style, output=output)
    while True:
        try:
            text = prompt.prompt()
        except KeyboardInterrupt:
            continue
        except EOFError:
            return
        try:
            out = session.handle(text)
        except EOFError:
            return
        if out:
            print_formatted_text(FormattedText(out), style=style, end="", output=output)


def plain_main(axiom: Optional[Category] = GOAL_CATEGORY):
    session = Session(axiom=axiom)
    print(banner(axiom))
    while True:
        try:
            text = input(session.prompt)
            while not is_complete(text):
                text += "\n" + input(".. ")
        except EOFError:
            print()
            return
        try:
            out = session.handle(text)
        except EOFError:
            return
        print("".join(piece for _, piece in out), end="")

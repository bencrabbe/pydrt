"""A parser for the concrete syntax, built with Lark (https://github.com/lark-parser/lark).

    p ::= (d ;)* [d | e]            (a program: definitions, then a term)
    d ::= define x = e
        | word w [: C] = e          (a lexical entry, C an AB category)
        | category A : T            (optional: the type of category atom A)
    e ::= let x = e in e | if e then e else e
        | e == e | e < e | e + e | e - e | e * e
        | e e                       (application, left associative)
        | x | 123 | true | false | "john" | (e)
        | {"a", "b"} | {("a", "b"), ...}  (a predicate given by its extension)
        | (lambda (x1[:T1] ... xn[:Tn]) e)
    T ::= Int | Bool | t | Entity | e | T -> T | (T)  (arrow is right associative)
    C ::= A | C / C | C \\ C | (C)  (A an atom: S, NP, N, …; slashes associate left)

A quoted string is an entity constant, of type `Entity` (also written `e`,
as in formal semantics); `t` is another name for `Bool`. Bare names are
variables. A set of entities, or of n-tuples of entities, is a predicate of
type e -> t, or e -> ... -> e -> t.

Abstractions are written as in Scheme. `(lambda (x y) e)` is sugar for
`(lambda (x) (lambda (y) e))`, so every function still takes one argument.
`λ` may be used instead of `lambda`. Definitions are separated by `;`
(newlines and blank lines are just whitespace, so a term may span several
lines). `#` starts a comment that runs to the end of the line.

The grammar below says the same thing as the table above, with one rule per
precedence level (lowest first). Lark turns it into an LALR(1) parser and a
parse tree; `ToAST` then turns the parse tree into the term classes of
`syntax.py`.

`in` is reserved, except where a term starts: `define in = {...}` and `in x y`
are accepted, but as an argument it needs parentheses, `f (in)`.
"""
from __future__ import annotations

from lark import Lark, Transformer, v_args
from lark.exceptions import LarkError, UnexpectedCharacters, UnexpectedInput, VisitError

from .syntax import (Term, Var, Lam, App, IntLit, BoolLit, EntLit, SetLit, If, Let, Prim,
                     Type, TInt, TBool, TEntity, TArrow, Define, Program,
                     Category, CAtom, CSlash, Word, CategoryType)


class ParseError(Exception):
    pass


GRAMMAR = r"""
    program: (_item ";")* [_item | expr]
    _item: definition | word | catdecl
    catdecl: "category" NAME ":" type
    definition: "define" (NAME | IN) "=" expr
    word: "word" (NAME | STRING) [":" category] "=" expr

    // AB categories: slashes are left associative, S\NP/NP = (S\NP)/NP
    ?category: cat_atom
             | category SLASH cat_atom        -> cslash
    ?cat_atom: NAME                           -> catom
             | "(" category ")"

    // let and if extend as far right as possible
    ?expr: let | cond | comparison

    // the parentheses delimit the body, so a lambda is an atom
    lam: "(" _LAMBDA "(" param+ ")" expr ")"
    // an annotation ends at the next parameter name, so
    // (lambda (f:Int -> Int x:Int) f x) needs no parentheses
    param: NAME [":" type]
    let: "let" NAME "=" expr "in" expr
    cond: "if" expr "then" expr "else" expr

    // == and < do not chain; + - * are left associative
    ?comparison: additive
               | additive CMP additive        -> prim
    ?additive: multiplicative
             | additive ADDOP multiplicative  -> prim
    ?multiplicative: application
                   | multiplicative MULOP application -> prim

    // application is left associative; a let or if may be the
    // last argument, as in   f if b then 1 else 2
    // "in" closes a let, but it cannot do so where a term starts: there it is
    // an ordinary name, so a relation can be called in, as in   (in x y)
    ?application: atom
                | IN                      -> var
                | application atom            -> app
                | application (let | cond)    -> app

    ?atom: NAME                               -> var
         | INT                                -> int
         | STRING                             -> entity
         | "{" [element ("," element)*] "}"   -> relation
         | "true"                             -> true
         | "false"                            -> false
         | "(" expr ")"
         | lam

    // an element of a relation: one entity, or a tuple of two or more
    element: STRING
           | "(" STRING ("," STRING)+ ")"

    // types: the arrow is right associative
    ?type: type_atom
         | type_atom "->" type                -> tarrow
    ?type_atom: "Int"                         -> tint
              | ("Bool" | "t")                -> tbool
              | ("Entity" | "e")              -> tentity
              | "(" type ")"

    _LAMBDA: "lambda" | "λ"
    SLASH: "/" | "\\"
    CMP: "==" | "<"
    ADDOP: "+" | "-"
    MULOP: "*"
    NAME: /(?!(lambda|define|word|category|let|in|if|then|else|true|false)\b)[A-Za-z_][A-Za-z0-9_']*/
    IN: "in"
    INT: /\d+/
    STRING: /"[^"\n]+"/

    // comments: from # to the end of the line
    COMMENT: /#[^\n]*/

    %import common.WS
    %ignore WS
    %ignore COMMENT
"""


@v_args(inline=True)
class ToAST(Transformer):
    """Parse tree -> terms of syntax.py, one method per grammar rule."""

    def var(self, name):          return Var(str(name))
    def int(self, tok):           return IntLit(int(tok))
    def entity(self, tok):        return EntLit(str(tok)[1:-1])
    def element(self, *toks):     return tuple(str(t)[1:-1] for t in toks)

    def relation(self, *elements):
        elements = [e for e in elements if e is not None]   # {} has a placeholder
        arities = {len(e) for e in elements}
        if len(arities) > 1:
            raise ParseError("all tuples of a relation must have the same length")
        return SetLit(frozenset(elements), arities.pop() if arities else 1)
    def true(self):               return BoolLit(True)
    def false(self):              return BoolLit(False)
    def app(self, fun, arg):      return App(fun, arg)
    def prim(self, l, op, r):     return Prim(str(op), l, r)
    def let(self, x, value, body): return Let(str(x), value, body)
    def tint(self):               return TInt()
    def tbool(self):              return TBool()
    def tentity(self):            return TEntity()
    def tarrow(self, a, r):       return TArrow(a, r)

    def definition(self, x, value): return Define(str(x), value)
    def catom(self, name):        return CAtom(str(name))
    def catdecl(self, name, ty):  return CategoryType(str(name), ty)
    def cslash(self, res, slash, arg): return CSlash(res, str(slash), arg)

    def word(self, w, category, value):
        w = str(w)
        if w.startswith('"'):
            w = w[1:-1]
        return Word(w.lower(), category, value)
    def program(self, *items):
        *defs, last = items
        if isinstance(last, (Define, Word, CategoryType)):
            defs, last = defs + [last], None
        return Program(tuple(defs), last)

    def param(self, x, ty):       return (str(x), ty)

    def lam(self, *items):
        *params, body = items
        for x, ty in reversed(params):   # (lambda (x y) e) = (lambda (x) (lambda (y) e))
            body = Lam(x, body, ty)
        return body
    def cond(self, c, t, e):      return If(c, t, e)

_parser = Lark(GRAMMAR, parser="lalr", start=["expr", "program", "category"],
               maybe_placeholders=True)


def parse(src: str) -> Term:
    """Parse a single term (no definitions)."""
    return _parse(src, "expr")


def parse_program(src: str) -> Program:
    """Parse definitions followed by an optional term."""
    return _parse(src, "program")


def parse_category(src: str) -> Category:
    """Parse an AB category such as NP or (S\\NP)/NP."""
    return _parse(src, "category")


def _parse(src: str, start: str):
    try:
        tree = _parser.parse(src, start=start)
    except UnexpectedCharacters as e:
        raise ParseError(f"unexpected character {e.char!r} at line {e.line}, column {e.column}") from None
    except UnexpectedInput as e:
        tok = getattr(e, "token", None)
        if tok is None or tok.type == "$END":
            raise ParseError("unexpected end of input") from None
        raise ParseError(f"unexpected {str(tok)!r} at line {e.line}, column {e.column}") from None
    except LarkError as e:
        raise ParseError(str(e)) from None
    try:
        return ToAST().transform(tree)
    except VisitError as e:             # Lark wraps errors raised in ToAST
        if isinstance(e.orig_exc, ParseError):
            raise e.orig_exc from None
        raise

"""Abstract syntax of the (simply typed) lambda calculus.

Terms are immutable dataclasses. Lambda binders carry an optional type
annotation so that step 2 (the type checker) can use the same classes;
the evaluator ignores annotations.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------- types
# Only declared here so terms can be annotated; the checker comes later.
class Type:
    pass


@dataclass(frozen=True)
class TInt(Type):
    def __str__(self): return "Int"


@dataclass(frozen=True)
class TBool(Type):
    def __str__(self): return "Bool"


@dataclass(frozen=True)
class TEntity(Type):
    """The type of individuals (type e in formal semantics)."""
    def __str__(self): return "Entity"


@dataclass(frozen=True)
class TArrow(Type):
    arg: Type
    res: Type

    def __str__(self):
        left = f"({self.arg})" if isinstance(self.arg, TArrow) else str(self.arg)
        return f"{left} -> {self.res}"


# ---------------------------------------------------------------- terms
class Term:
    pass


@dataclass(frozen=True)
class Var(Term):
    """A variable occurrence:  x"""
    name: str

    def __str__(self): return self.name


@dataclass(frozen=True)
class Lam(Term):
    """An abstraction:  (lambda (x:T) body)   (the annotation T is optional)

    (lambda (x y) body) is parsed as nested one-parameter Lams, and nested
    Lams are printed back as a single lambda with several parameters.
    """
    param: str
    body: Term
    param_type: Optional[Type] = None

    def __str__(self):
        params, body = [], self
        while isinstance(body, Lam):
            t = body.param_type
            # an annotation ends at the next parameter name, so arrow
            # types need no parentheses:  (lambda (f:Int -> Int x:Int) f x)
            params.append(body.param if t is None else f"{body.param}:{t}")
            body = body.body
        return f"(lambda ({' '.join(params)}) {body})"


@dataclass(frozen=True)
class App(Term):
    """An application:  fun arg"""
    fun: Term
    arg: Term

    def __str__(self):
        f = f"({self.fun})" if isinstance(self.fun, (If, Let)) else str(self.fun)
        a = str(self.arg) if isinstance(self.arg, (Var, IntLit, BoolLit, EntLit, SetLit, Lam)) else f"({self.arg})"
        return f"{f} {a}"


# Base constants and a few primitives give the calculus something to compute
# with, and give the type checker base types (Int, Bool) to work with.

@dataclass(frozen=True)
class IntLit(Term):
    value: int

    def __str__(self): return str(self.value)


@dataclass(frozen=True)
class BoolLit(Term):
    value: bool

    def __str__(self): return "true" if self.value else "false"


@dataclass(frozen=True)
class EntLit(Term):
    """An entity constant:  "john"   (any quoted string)"""
    name: str

    def __str__(self): return f'"{self.name}"'


@dataclass(frozen=True)
class SetLit(Term):
    """A predicate given by its extension in the model.

        {"john", "mary"}                  : e -> t
        {("john", "mary"), ("mary", "bill")} : e -> e -> t

    Each element is a tuple of entity names; all tuples have `arity` names.
    Applying the predicate to entities a1 ... an gives true iff the tuple
    (a1, ..., an) is in the set.
    """
    tuples: frozenset
    arity: int = 1

    def __str__(self):
        def show(tup):
            names = ", ".join(f'"{n}"' for n in tup)
            return names if len(tup) == 1 else f"({names})"
        return "{" + ", ".join(show(t) for t in sorted(self.tuples)) + "}"


@dataclass(frozen=True)
class If(Term):
    cond: Term
    then: Term
    else_: Term

    def __str__(self): return f"if {self.cond} then {self.then} else {self.else_}"


@dataclass(frozen=True)
class Let(Term):
    """let x = e in body   (sugar for ((lambda (x) body) e), kept for readability)"""
    name: str
    value: Term
    body: Term

    def __str__(self): return f"let {self.name} = {self.value} in {self.body}"


@dataclass(frozen=True)
class Prim(Term):
    """A binary primitive operation: +, -, *, ==, <"""
    op: str
    left: Term
    right: Term

    def __str__(self): return f"({self.left} {self.op} {self.right})"


# ---------------------------------------------------------------- programs
# A program is a sequence of top-level definitions, optionally followed by
# a term. Definitions are not terms: they only make sense at top level.

@dataclass(frozen=True)
class Define:
    """define x = e   (binds x for the rest of the program / REPL session)"""
    name: str
    value: Term

    def __str__(self): return f"define {self.name} = {self.value}"


# ---------------------------------------------------------------- lexicon
KEYWORDS = {"lambda", "define", "word", "category", "let", "in", "if", "then", "else", "true", "false"}

# AB categorial grammar: a category is an atom (S, NP, N, …) or a functor
# X/Y (looks for a Y on its right to give an X) or X\Y (looks for a Y on
# its left). Slashes associate to the left: S\NP/NP = (S\NP)/NP.

class Category:
    pass


@dataclass(frozen=True)
class CAtom(Category):
    name: str

    def __str__(self): return self.name


@dataclass(frozen=True)
class CSlash(Category):
    """result/arg  (slash '/')  or  result\\arg  (slash '\\')"""
    result: Category
    slash: str
    arg: Category

    def __str__(self):
        # printed fully bracketed for readability: (S\NP)/NP, not S\NP/NP
        res = f"({self.result})" if isinstance(self.result, CSlash) else str(self.result)
        arg = f"({self.arg})" if isinstance(self.arg, CSlash) else str(self.arg)
        return f"{res}{self.slash}{arg}"


@dataclass(frozen=True)
class Word:
    """word every : (S/(S\\NP))/N = (lambda (P:e -> t Q:e -> t) …)

    A lexical entry: a word, an optional syntactic category, and its meaning.
    A word may have several entries (lexical ambiguity)."""
    word: str
    category: Optional[Category]
    value: Term

    def __str__(self):
        cat = f" : {self.category}" if self.category is not None else ""
        bare = self.word.isidentifier() and self.word not in KEYWORDS
        word = self.word if bare else f'"{self.word}"'
        return f"word {word}{cat} = {self.value}"


@dataclass(frozen=True)
class CategoryType:
    """category N : e -> t

    Declares the semantic type of an atomic category. Optional: categories
    have no meaning of their own, but once N is declared, every word whose
    category mentions N is checked against it (in typed mode)."""
    name: str
    type: Type

    def __str__(self): return f"category {self.name} : {self.type}"


@dataclass(frozen=True)
class Program:
    defs: tuple = ()
    body: Optional[Term] = None

    def __str__(self):
        parts = [str(d) for d in self.defs]
        if self.body is not None:
            parts.append(str(self.body))
        return ";\n".join(parts)

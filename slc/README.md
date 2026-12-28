# slc: a small typed lambda calculus

slc is a simply typed lambda calculus for teaching formal semantics. It has
entities and models, quantifiers, a lexicon, and a small categorial grammar
that turns a sentence into a formula. `usem/` uses its terms, its
normalizer and its evaluator.

```
pip install lark prompt_toolkit pytest
python -m slc                 # the interactive terminal
python -m pytest tests        # the tests
```

Run these commands from the folder that contains `slc/`.

## Terms and types

```
λ> let add = (lambda (x:Int y:Int) x + y) in add 1 41
42 : Int
λ> :type (lambda (P:e -> t x:e) P x)
(Entity -> Bool) -> Entity -> Bool
```

`e` is the type of entities and `t` that of truth values. Every parameter of
a `lambda` needs a type; `:untyped` turns the checking off.

## A model

Entities are quoted strings. A property is a set of entities, and a relation a
set of pairs:

```
λ> define student = {"john", "mary"}
student : Entity -> Bool
λ> define sleeps = {"john", "mary", "sue"}
sleeps : Entity -> Bool
λ> forall (lambda (x:e) implies (student x) (sleeps x))
true : Bool
```

The logical constants are `and`, `or`, `not`, `implies`, `exists`, `forall` and
`iota` (*the*).

## A sentence

A word has a category and a meaning, and `:parse` gives the formula of a
sentence:

```
λ> word student : N = student
word student : N  meaning : Entity -> Bool
λ> word sleeps : S\NP = sleeps
word sleeps : S\NP  meaning : Entity -> Bool
λ> word every : (S/(S\NP))/N = (lambda (P:e -> t Q:e -> t) forall (lambda (x:e) implies (P x) (Q x)))
word every : (S/(S\NP))/N  meaning : (Entity -> Bool) -> (Entity -> Bool) -> Bool
λ> :parse every student sleeps
[[every student] sleeps]
  forall (lambda (x:Entity) implies (student x) (sleeps x)) : Bool
```

`:set output eval` gives its truth value instead. `:load FILE` reads
definitions and words from a file, such as `tests/data/fragment.slc`, and
`:help` lists the other commands.

## Files

| File | Content |
|---|---|
| `syntax.py`, `parser.py` | terms and types; the concrete syntax |
| `typechecker.py` | the type of a term |
| `env.py`, `values.py`, `evaluator.py` | evaluation with environments and closures |
| `normalize.py` | β-reduction |
| `lexicon.py`, `grammar.py` | words; the chart parser |
| `repl.py` | the interactive terminal |

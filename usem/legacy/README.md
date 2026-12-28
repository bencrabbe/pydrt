# usem: free word order, Hepple-style

An experiment next to the directional grammar of `slc` (see `teaching/`):
what if words combined by their **types alone**, with no word order? This
is a chart parser for the implicational fragment of linear logic (the
Lambek calculus without order, LP), following

> Mark Hepple (1996). A compilation-chart method for linear categorial
> deduction. *COLING 1996*.

A longer write-up of the method, with worked examples (*John loves Mary*,
*every student read a book*), is in [`doc/usem.pdf`](doc/usem.pdf)
(source: [`doc/usem.tex`](doc/usem.tex)).

It reuses slc's terms, parser and β-normalizer (`slc.syntax`,
`slc.parser`, `slc.normalize`) and evaluates readings in an slc model.

```
python -m usem usem/fragments/quantifiers.usem every student read a book --eval
1. exists (lambda (y) and (book y) (forall (lambda (x) implies (student x) (read x y))))  = false
2. forall (lambda (x) implies (student x) (exists (lambda (y) and (book y) (read x y))))  = true

python -m usem usem/fragments/quantifiers.usem --derivations   # one sentence per line
python -m usem usem/fragments/names.usem john --axiom e_s
```

Any order of the five words gives the same two readings.

## Stage 1: CKY with sets instead of spans

An item is `(index set, type, term)`. Word *i* starts as `{i} : A : m`,
its type and meaning. One rule:

    φ : A -> B : f      ψ : A : a      φ ∩ ψ = ∅
    --------------------------------------------
              φ ∪ ψ : B : f a

Compare CKY: two items combine when their **spans are adjacent**, and the
result covers the union. Here they combine when their **index sets are
disjoint**. Disjointness is linearity: each word is used exactly once,
so *john john reads mary* and *john reads* get no reading. Adjacency was
the only thing that encoded order, so dropping it gives free word order,
and the type of a word is its whole grammar.

The chart is driven by an agenda and **packed**: an item is a pair (index
set, type), with a list of the ways it was built. Terms are spelled out
only for the goal, which is *the set of all indices* with *the axiom*
type (`t` by default, `--axiom` to change it). Each distinct β-normal form
is a reading.

**Labels.** With no order, nothing tells the subject from the object:
with `reads : e -> e -> t`, *john reads mary* has two readings,
`read "john" "mary"` and `read "mary" "john"` (`fragments/names_unlabelled.usem`).
Labelled atoms stand in for case marking: `reads : e_o -> e_s -> t`,
`john : e_s`, `mary : e_o` give one (`fragments/names.usem`). An atom's base
type is its name up to `_`, so `e_s` and `e_o` are both entities.

## Stage 2: higher-order types, by compilation

A quantifier has a higher-order type: `every : (e -> t) -> (e -> t) -> t`.
Its arguments are functions, built by abstracting over an entity that is
not a word of the sentence: a **hypothesis**. Hepple compiles such types
into first-order ones before parsing. For each argument `A -> B` of a
word `X : (A -> B) -> C`:

* a new **hypothesis** `{i} : A : h_i`, with a fresh index and variable,
* and the **residual** `{X} : B⟨i⟩ -> C`: an argument of atomic type
  `B` that must contain hypothesis *i*.

The rule becomes

    φ : B⟨α⟩ -> C : f      ψ : B : u      φ ∩ ψ = ∅,   α ⊆ ψ
    ----------------------------------------------------------
                 φ ∪ ψ : C : f (λh_α. u)

which abstracts over the hypotheses in α when the argument is consumed.
Compilation recurses: `A` may be higher-order itself (its own hypotheses
are excised in turn), and an argument `A1 -> A2 -> B` gives two hypotheses
abstracted over in order (`usem/ftypes.py`, `compile_type`).

For *every student read a book* (indices: every 0, student 1, read 2,
a 3, book 4; hypotheses 5–8):

    every   : t_n⟨5⟩ -> t⟨6⟩ -> t      h5 : e_s   h6 : e_s
    a       : t_n⟨7⟩ -> t⟨8⟩ -> t      h7 : e_o   h8 : e_o
    student : e_s -> t_n    book : e_o -> t_n    read : e_o -> e_s -> t

The verb is saturated by hypotheses, `{2,6,8} : t : read h8 h6`, and
then either quantifier can take it first. Whichever takes it first is
inside the other: ∀>∃ or ∃>∀.

    [[every λh5.[student h5]] λh6.[[a λh7.[book h7]] λh8.[[read h8] h6]]]   ∀>∃
    [[a λh7.[book h7]] λh8.[[every λh5.[student h5]] λh6.[[read h8] h6]]]   ∃>∀

**Scope is α ⊆ ψ.** The condition says *where* a hypothesis may be
abstracted over: only by the residual of the word that introduced it,
and only once the hypothesis is inside the argument. It blocks *every*
taking `{1,6} : t_n : student h6` as its restrictor (α = {5}), and without
it hypotheses escape their binders: the test `test_alpha_condition_is_needed`
turns it off and gets readings with free `h` variables.

**Cooper storage.** The analogy is close. Introducing the hypothesis
`h6 : e_s` is putting the quantifier *every student* in store and leaving
a variable in its place; the verb combines with the variable as if it were
a name; consuming the residual `t⟨6⟩` with α ⊆ ψ is retrieval: the
quantifier is applied to `λh6. u` at the point where `u` contains the
variable. The order of retrievals is the scope order. Unlike Cooper
storage, the "store" is checked by the logic: linearity makes sure each
hypothesis is used exactly once and retrieved exactly once.

**Labels again** (`fragments/quantifiers.usem`). Case labels pair a
determiner with its noun (`every`, `student`: nominative `e_s`; `a`,
`book`: accusative `e_o`), and `t_n` marks the proposition a noun makes,
so that a noun can be a restrictor but not a nuclear scope. Without `t_n`
(`fragments/quantifiers_no_tn.usem`) the sentence has 8 readings,
including *every reader of a book is a student*: in a free-order logic,
every lexical distinction has to be in the types.

## Files

| | |
|---|---|
| `ftypes.py` | types with labelled atoms; compilation into first-order types and hypotheses |
| `lexicon.py` | fragments: `word : type = meaning;` and slc `define`s for the model |
| `chart.py` | the agenda-driven, packed chart; readings |
| `__main__.py` | the command line |
| `doc/` | a LaTeX note on the method (`usem.tex`, `usem.pdf`) |
| `fragments/` | `names`, `names_unlabelled` (stage 1); `quantifiers`, `quantifiers_no_tn` (stage 2) |
| `tests/test_legacy.py` | both stages |

## Open ends

* Meanings are untyped slc terms: nothing checks that a word's meaning
  has the (unlabelled) type of its entry.
* Ambiguous words are handled by running one chart per choice of entries.
  Fine for small fragments, exponential in the number of ambiguous words.
* Hepple's method also covers the directional Lambek calculus (with an
  ordering on indices); only the order-free (LP) case is here.
* Spurious ambiguity: different derivations with the same normal form are
  merged after the fact, by comparing normal forms.

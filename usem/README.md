# usem (unordered semantics): order-free semantic parsing with typed λ-terms

Two documents go with the code:

- [`doc/tutorial.pdf`](doc/tutorial.pdf): how to write a grammar with
  drterm, the REPL, in eleven exercises. Start here. The grammars are in `tutorial/`
  (`python -m usem usem/tutorial/ex1.usem`, … `ex11.usem`).
- [`doc/usem.pdf`](doc/usem.pdf): the technical document ("the note" below),
  on the formal choices behind the parser.

The method:

1. Words combine by their types alone, with no word order.
2. Higher-order types (quantifiers) are compiled into first-order pieces
   plus a hypothesis store (Hepple 1996).
3. A chart over index sets builds a packed forest of all readings.
4. Arc-factored scores choose among the readings. Word order, case and
   other features come back here.

It reuses slc's terms, term parser, β-normalizer and evaluator. Meanings
are first-order formulas or DRSs (see the section on DRSs below).

## drterm, the REPL

```
python -m usem usem/fragments/quantifiers.usem
drterm> :parse every student read a book
the best reading (28 items):
1. 8.5  forall (lambda (x1) implies (student x1) (exists (lambda (x2) and (book x2) (read x1 x2))))  = true
drterm> :next
2. 8  exists (lambda (x1) and (book x1) (forall (lambda (x2) implies (student x2) (read x2 x1))))  = false
drterm> :set notation logic
drterm> :parse every student read a book
the best reading (28 items):
1. 8.5  ∀x1.(student(x1) → ∃x2.(book(x2) ∧ read(x1, x2)))  = true
drterm> :parse a[case=acc] book every[case=nom] student read
```

Everything is written by hand, in statements separated by `;`:

```
define student = {"john", "mary"}                       # the model (any slc statement)
entry every[pos=DET] : (e -> t) -> (e -> t) -> t =      # lexicon: form[features] : type = meaning
    (lambda (P Q) forall (lambda (x) implies (P x) (Q x)))
rule [pos=V] -0-> [case=nom] = 2                        # toy score: weight of matching arcs
rule [] -0-> [kind=hyp, bslot=0] {dir=left, dist=1} = 1
```

A sentence is a list of tokens with optional features, such as
`every[case=nom] student read`.

**Lexicon.** An entry applies to a token when:
- the token's lemma (its `lemma` feature, or else its form) is the entry's form;
- the features they share agree.

The node then has the features of both.

A function defined with a lambda is unfolded in the meanings of the entries
that follow: with
`define mod = (lambda (M P x) merge (P x) (M x))`, an entry can be written
`entry lazy : (e -> d) -> e -> d = mod (lambda (x) cond (lazy x))`.

**Scores.** A rule `[HEAD] -SLOT-> [DEP] {ARC} = W` adds W to every arc
r -j-> r′ that matches it:
- HEAD and DEP are feature patterns on the nodes;
- SLOT is a number, or `*` for any slot;
- the optional ARC pattern tests `dir` (left / right / same: the side of the
  dependent) and `dist`;
- a value `?x` is a variable, shared within one rule;
- W is a number or an expression over the arc distance `dist`, using
  `+ - * / **` and `log sqrt exp abs min max`. For example,
  `rule [] -*-> [] = -dist` prefers readings whose functors are close to
  their arguments, and `-log(dist)` makes the same preference sublinear.

**Node features.**
- Every word gets `id`, `kind=word`, `word`, `lemma` and `i` (its position).
- A hypothesis gets `kind=hyp`, `binder` (the binder's word), `bslot` (the
  binder's slot that discharges it), and `i`, the position of its binder
  (Section 6.2 of the note). It also inherits the binder's other features,
  such as case.

**Readings.** `:parse` prints the best reading, with its score,
its β-normal term and, by default, its truth value in the model.
- `:next` prints the next best reading of the same sentence, and so on. The
  readings are computed on demand (an A* search, Appendix B of the note), so the
  number of readings is not known; `:chart` builds everything and gives it.
- `:set k N` makes `:parse` print the N best readings at once.
- Bound variables are renamed x1, x2, … in binding order, outermost first.
- `:set notation logic` prints the term in the usual notation: ∀ ∃ ι,
  infix ∧ ∨ →, prefix ¬, and P(a, b) for predicates.
- The arcs of a reading are hidden; `:set arcs on` shows them, and
  `:set arcs why` adds each arc's score and the rules that fired.
- The universal determiners use slc's `implies`, so they read
  `forall (lambda (x) implies (P x) (Q x))`.

**Commands.**

| command | |
|---|---|
| `:parse S`, `:next` | the best reading (score, term and truth value), then the next ones |
| `:nodes S` | the words and the hypothesis store, with compiled types and features |
| `:chart S` | the items (head, index set, type) and hyperedges, with arc scores and the number of readings; exhaustive, so slow on long sentences (Ctrl-C stops) |
| `:set k N`, `:set output both\|normal\|eval`, `:set notation slc\|logic`, `:set drs box\|linear\|term`, `:set arcs off\|on\|why` | display (defaults: 1, both, slc, box, off). `logic` prints terms as ∀x1.(student(x1) → …); `arcs on` lists each reading's arcs, `arcs why` adds each arc's score and the rules that fired |
| `:lexicon`, `:rules`, `:clear lexicon\|rules\|all`, `:axiom A` | the grammar (the statement `axiom A` sets the goal type in a file) |
| `:units [pi1 …]`, `:units clear`, `:merge (pi1, pi2)` | discourse units (each `:parse` over `d` stores its best reading as πn) and their merge |
| `:tell S` | tell a sentence into the discourse context πctx, for DRSs: the first of its 5 best readings (k if it is higher) that makes the context true |
| `:env`, `:domain`, `:type T`, `:load F`, `:reset`, `:help`, `:quit` | as in slc |

## Code

| | |
|---|---|
| `ftypes.py` | types; compiled types `B<h1,h2> -> C`; Hepple's decomposition |
| `lexicon.py` | tokens with features; `Entry`; the `Lexicon` protocol and `ManualLexicon` |
| `nodes.py` | the nodes: words 1..n, then the hypothesis store h1..hm |
| `scoring.py` | the `Scorer` protocol, `arc(head, slot, dep, nodes) -> float`, and the toy `RuleScorer` |
| `logic.py` | `show_logic(term)`: a term in the usual notation, ∀x1.(student(x1) → …), for `:set notation logic` |
| `drs.py` | boxes; `to_box` (readout of DRS terms), `to_fol` (translation), `is_true` (truth in the model), `show_box`, `show_linear` |
| `discourse.py` | units; `read_unit` (readout with anaphora inside the sentence resolved), `merge`, accessibility |
| `chart.py` | the exhaustive agenda algorithm on items (head, index set, type); the forest; `count`, `kbest` (exact Viterbi); terms on derivations |
| `search.py` | the A* search: the best reading, and the next ones on demand |
| `drterm.py` | drterm, the REPL |
| `fragments/quantifiers.usem` | the note's examples, with a model and toy rules |
| `sample.usem` | the sample grammar, in one file: all the exercises of the tutorial together, a larger vocabulary and a blocks world after SHRDLU; the model, the lexicon, commented scoring rules and sentences to try. `python -m usem usem/sample.usem` |
| `tutorial/ex1.usem` … `ex11.usem` | the grammars of the tutorial, one per exercise, each loadable alone |
| `tests/test_tutorial.py` | replays the drterm sessions printed in `doc/tutorial.tex` and compares the output |
| `tests/test_core.py` | checks against the note (6 and 53 items, 16 + 16 derivations, ...) |
| `tests/test_search.py` | checks the A* search against the exhaustive one, on the sentences of the sample grammar and with random weights |
| `legacy/` | the first prototype (labelled atoms, terms in items), kept for reference |

```
python -m pytest usem
```

## Toward the large-scale version (not implemented yet)

The parser only sees two interfaces, so a second implementation can
replace the hand-written parts without touching the chart:

- **`Lexicon.lookup(token) -> [Entry]`**: built from a spaCy analysis instead
  of `entry` statements. The UPOS, morphological features and lemma become
  token features, and types and meanings are assigned by rules or learned.
- **`Scorer.prepare(nodes)` / `Scorer.arc(head, slot, dep, nodes)`**: a
  neural arc scorer. `prepare` encodes the sentence once, as a biaffine
  scorer over contextual embeddings would. Hypotheses can be represented
  through their binder and slot.

Things to settle there:

- **Lexical ambiguity.** It is handled by one chart per choice of entries,
  which is fine for toy fragments and exponential in general. Entries should
  rather share one chart, keyed by word position.
- **Meaning language.** The DRS encoding of the next section is meant to be
  the one the large-scale version uses too, with events and
  thematic roles added, and output in the Parallel Meaning Bank's format.
- **Pruning.** With a best-first agenda driven by the scores, low-scoring
  items are built late or not at all (Section 7.6).

## DRSs (Section 8 of the note)

```
python -m usem usem/sample.usem
drterm> :parse every student reads a book
the best reading (32 items):
1. 8.5  = true
   ┌────────────────────────────────────────┐
   │                                        │
   ├────────────────────────────────────────┤
   │                   ┌──────────────────┐ │
   │ ┌─────────────┐   │ x2 x3            │ │
   │ │ x1          │   ├──────────────────┤ │
   │ ├─────────────┤ ⇒ │ book(x2)         │ │
   │ │ student(x1) │   │ read(x3, x1, x2) │ │
   │ └─────────────┘   │ at(x3, now)      │ │
   │                   └──────────────────┘ │
   └────────────────────────────────────────┘
stored the best reading as π1
drterm> :units clear
units and context cleared (numbering restarts at π1)
drterm> :set drs linear
drs = linear
drterm> :parse pedro owns a donkey
the best reading (19 items):
1. 5.5  [x1 x2 | x1 = pedro, donkey(x2), owns(x1, x2)]  = true
stored the best reading as π1
drterm> :parse it[coref=1.4] sleeps
the best reading (9 items):
1. 2  [x1 x2 | x1 = ?p1, sleep(x2, x1), at(x2, now)]  (open: ?p1 → π1.4)
stored the best reading as π2
drterm> :merge (pi1, pi2)
π3  π1 ⊕ π2  [x1 x2 x3 x4 | x1 = pedro, donkey(x2), owns(x1, x2), x3 = x2, sleep(x4, x3), at(x4, now)]  = true
drterm> :parse every farmer owns a donkey
the best reading (28 items):
1. 8.5  [ | [x1 | farmer(x1)] ⇒ [x2 | donkey(x2), owns(x1, x2)]]  = true
stored the best reading as π4
drterm> :parse it[coref=4.5] sleeps
the best reading (9 items):
1. 2  [x1 x2 | x1 = ?p2, sleep(x2, x1), at(x2, now)]  (open: ?p2 → π4.5)
stored the best reading as π5
drterm> :merge (pi4, pi5)
cannot merge: ?p2 := x2 is not possible: x2 is not accessible, it is declared in the consequent of the implication [x1 | farmer(x1)] ⇒ [x2 | donkey(x2), owns(x1, x2)]
```


The chart, the forest and the scorer never look at meanings: terms are only
built when a reading is read off. So DRSs need no change to the parser,
only another meaning language for the entries, a goal type `d`, and a
readout from normal forms to boxes.

**Encoding: λ-DRT with binder constants.** DRSs are slc terms built from a
few constants. Discourse referents are λ-bound, like the variables of
`exists` today, so slc's capture-avoiding β-reduction renames them and two
merged boxes can never clash.

| constant | type | read off as |
|---|---|---|
| `cond φ` | t → d | the box [ ∣ φ ] |
| `merge K1 K2` | d → d → d | K1 ⊕ K2: union of referents and of conditions |
| `new (λx. K)` | (e → d) → d | K with x added to its universe |
| `imp (λx. K1) (λx. K2)` | (e → d) → (e → d) → d | the condition [x ∣ K1] ⇒ K2; x is accessible in K2 |
| `neg K` | d → d | the condition ¬K |
| `pre (λx. K1) (λx. K2)` | (e → d) → (e → d) → d | K2, presupposing [x ∣ K1], which is bound or accommodated |

```
entry a[pos=DET]     : (e -> d) -> (e -> d) -> d = (lambda (P Q) new (lambda (x) merge (P x) (Q x)))
entry every[pos=DET] : (e -> d) -> (e -> d) -> d = (lambda (P Q) imp P Q)
entry no[pos=DET]    : (e -> d) -> (e -> d) -> d = (lambda (P Q) neg (new (lambda (x) merge (P x) (Q x))))
entry student[pos=N] : e -> d = (lambda (x) cond (student x))
entry read[pos=V]    : e -> e -> d = (lambda (x y) cond (read x y))
```

The constants need no definition. With the goal type `d` (the statement
`axiom d` in a file, or `:axiom d`), *every student read a book* has the
same 32 readings and the same scores as with the first-order lexicon.

**Readings.** A reading whose term has a DRS constant at its head is read
off as a box (`to_box` in `drs.py`):
- referents are named x1, x2, … in display order; the two abstractions of
  `imp` get the same referent;
- readings with the same box (up to the names of referents and the order of
  conditions) are listed once, with the best score;
- `:set drs box | linear | term` prints the box drawn, on one line, or the
  λ-term itself;
- the truth value is that of the box's translation to first-order logic
  (`to_fol`), computed directly on the box (`is_true`): [x̄ ∣ C̄] ↦ ∃x̄ (∧C̄), [x̄ ∣ C̄] ⇒ K ↦ ∀x̄ (∧C̄ → K*),
  ¬K ↦ ¬K*.

**Discourse (§8.6 of the note).**
- `:parse` over `d` stores the best reading as a unit πn; `:units` lists them (and the context πctx, once something is told), `:units pi2` (or `:units 2 3`, `:units ctx`) shows only the ones named; `:units clear` removes them all, the context included.
- A referring expression names its antecedent with a token feature, on the
  pronoun, the name or the determiner: `it[coref=1.4]`,
  `the[coref=1.4] donkey`, `john[coref=1.1]`, `this[coref=1.4] donkey`,
  `his[coref=.1] donkey` (the possessor). `1.4` is word 4 (words count from
  1) of π1, `.6` word 6 of the same sentence. The antecedent word may be a
  determiner, its noun, or a name.
- Without `coref`, definites and names are accommodated in the main box.
  Entries with the feature `accom=no` (pronouns, *this*, *his*) are refused.
- In the lexicon the metavariable is written `coref`; it is shown
  as `?p1`, `?p2`, … A unit with an unresolved metavariable is open and is
  not evaluated.
- An antecedent in the same sentence is resolved at readout (readings where
  it is not accessible are dropped); another unit's, by `:merge (pi1, pi2)`,
  which creates a new unit and leaves π1 and π2 unchanged.
- `:tell SENTENCE` stores the sentence as a unit and merges it into the
  context. Among the k best readings it takes the best that keeps the
  context true, else the best, and prints the new context (`:units ctx`
  shows it again).

**Later.** Antecedents are given by hand; a resolver would propose them,
with scores. Neo-Davidsonian events with thematic roles belong with the
large-scale version.

**References.**
- H. Kamp and U. Reyle (1993). *From Discourse to Logic*. Kluwer. DRT, accessibility, and the translation to first-order logic.
- J. Bos, E. Mastenbroek, S. McGlashan, S. Millies and M. Pinkal (1994). A compositional DRS-based formalism for NLP applications. *International Workshop on Computational Semantics*, Tilburg. λ-DRT and merge.
- R. Muskens (1996). Combining Montague semantics and discourse representation. *Linguistics and Philosophy* 19. Compositional DRT.
- P. Blackburn and J. Bos (2005). *Representation and Inference for Natural Language*. CSLI. The λ-calculus tools that λ-DRT builds on; their unpublished sequel, *Working with Discourse Representation Theory*, implements λ-DRT.
- Ph. de Groote (2006). Towards a Montagovian account of dynamics. *SALT 16*. Discourse referents as ordinary λ-bound variables.
- J. Bos (2008). Wide-coverage semantic analysis with Boxer. *STEP 2008*. λ-DRT at scale.
- L. Abzianidze et al. (2017). The Parallel Meaning Bank. *EACL 2017*. The DRS format of the large-scale target.

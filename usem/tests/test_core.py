"""The usem core and drterm, its REPL, checked against the worked examples of doc/usem.tex."""
import re
from itertools import permutations
from pathlib import Path

import pytest

from slc.normalize import free_vars
from usem import (Atom, ManualLexicon, RuleScorer, NoParse, analyse, count, parse_entry,
                    parse_rule, parse_tokens, parse_type, build_nodes)
from usem.drterm import Session, split_statements

FRAGMENT = Path(__file__).parent.parent / "fragments" / "quantifiers.usem"
SURFACE = "forall (lambda (x1) implies (student x1) (exists (lambda (x2) and (book x2) (read x1 x2))))"
INVERSE = "exists (lambda (x1) and (book x1) (forall (lambda (x2) implies (student x2) (read x2 x1))))"


@pytest.fixture
def session():
    s = Session()
    s.load(str(FRAGMENT))
    return s


def text(out):
    return "".join(p for _, p in out)


# ---------------------------------------------------------------- input syntax

def test_tokens_and_features():
    toks = parse_tokens("every[case=nom, num=sg] student read")
    assert [t.form for t in toks] == ["every", "student", "read"]
    assert toks[0].feats == {"case": "nom", "num": "sg"}
    assert parse_tokens("Went[lemma=go]")[0].lemma == "go"


def test_entry_applies_when_shared_features_agree():
    e = parse_entry("entry read[pos=V] : e -> e -> t = (lambda (x y) read x y)")
    assert e.applies_to(parse_tokens("read")[0])
    assert e.applies_to(parse_tokens("read[tense=past]")[0])
    assert not e.applies_to(parse_tokens("read[pos=N]")[0])


def test_rule_syntax_round_trip():
    r = parse_rule("rule [pos=V] -0-> [case=?c] {dir=left} = 2")
    assert str(r) == "rule [pos=V] -0-> [case=?c] {dir=left} = 2"
    assert parse_rule("rule [] -*-> [] = -1").slot is None


def test_weight_expressions_over_distance():
    from usem.lexicon import SyntaxErr
    lex = ManualLexicon()
    for e in ['entry john : e = "john"', 'entry mary : e = "mary"',
              "entry loves[pos=V] : e -> e -> t = (lambda (x y) love x y)"]:
        lex.add(parse_entry(e))
    sc = RuleScorer([parse_rule("rule [] -*-> [] = -2 * dist"),
                     parse_rule("rule [pos=V] -0-> [] = -log(max(1, dist))")])
    an = analyse(parse_tokens("john mary loves"), lex, sc)
    best = an.readings(2)
    assert [r.score for r in best] == pytest.approx([-6, -6 - __import__("math").log(2)])
    assert str(best[0].term) == 'love "mary" "john"'      # the nearer word is the subject
    for bad in ["__import__('os')", "dist.real", "x", "1 if dist else 2"]:
        with pytest.raises(SyntaxErr):
            parse_rule(f"rule [] -*-> [] = {bad}")


def test_split_statements_ignores_semicolons_in_strings_and_comments():
    src = 'define a = {"x;y"};  # a; comment\nentry b : e = "b"'
    assert split_statements(src) == ['define a = {"x;y"}', 'entry b : e = "b"']


# ---------------------------------------------------------------- decomposition

def test_hypothesis_store_follows_binders(session):
    toks = parse_tokens("every student read a book")
    nodes = build_nodes(toks, [session.lexicon.lookup(t)[0] for t in toks])
    assert [n.id for n in nodes] == ["1", "2", "3", "4", "5", "h1", "h2", "h3", "h4"]
    assert str(nodes[0].ctype) == "t<h1> -> t<h2> -> t"
    assert str(nodes[3].ctype) == "t<h3> -> t<h4> -> t"
    h = {n.id: n for n in nodes}
    assert (h["h3"].binder, h["h3"].bslot, h["h3"].position) == ("4", 0, 4)


# ---------------------------------------------------------------- chart (Section 7)

def test_john_loves_mary_chart():
    lex = ManualLexicon()
    for s in ['entry john : e = "john"', 'entry mary : e = "mary"',
              "entry loves : e -> e -> t = (lambda (x y) love x y)"]:
        lex.add(parse_entry(s))
    an = analyse(parse_tokens("john loves mary"), lex, RuleScorer())
    (f,) = an.forests
    assert len(f.items) == 6
    (goal,) = f.goals
    assert goal.head == "2" and count(f, goal) == 2


def test_every_student_read_a_book_chart(session):
    an = analyse(parse_tokens("every student read a book"), session.lexicon, RuleScorer())
    (f,) = an.forests
    assert len(f.items) == 53
    assert sorted((g.head, count(f, g)) for g in f.goals) == [("1", 16), ("4", 16)]


def test_best_two_readings_are_the_two_scopes(session):
    an = analyse(parse_tokens("every student read a book"), session.lexicon, session.scorer)
    best = an.readings(2)
    assert [str(r.term) for r in best] == [SURFACE, INVERSE]
    assert best[0].score > best[1].score
    for r in an.readings(40):
        assert not free_vars(r.term) & {f"x{i}" for i in range(1, 5)}


def test_k_best_scores_are_the_scores_of_their_arcs(session):
    an = analyse(parse_tokens("every student read a book"), session.lexicon, session.scorer)
    for r in an.readings(32):
        assert r.score == pytest.approx(sum(s for *_, s in r.arcs))
        assert len(r.arcs) == 8
    scores = [r.score for r in an.readings(32)]
    assert scores == sorted(scores, reverse=True) and len(scores) == 32


@pytest.mark.parametrize("order", list(permutations(range(5)))[::17])
def test_word_order_changes_scores_not_readings(session, order):
    words = "every student read a book".split()
    sent = " ".join(words[i] for i in order)
    an = analyse(parse_tokens(sent), session.lexicon, RuleScorer())
    assert an.count() == 32
    assert {str(r.term) for r in an.readings(32)} >= {SURFACE, INVERSE}


def test_case_marking_restores_the_subject_in_free_order(session):
    an = analyse(parse_tokens("a[case=acc] book every[case=nom] student read"),
                 session.lexicon, session.scorer)
    assert str(an.readings(1)[0].term) == SURFACE


def test_no_parse_messages(session):
    with pytest.raises(NoParse, match="no entry for dog"):
        analyse(parse_tokens("dog"), session.lexicon, session.scorer)
    with pytest.raises(NoParse):
        analyse(parse_tokens("john john"), session.lexicon, session.scorer)


def test_axiom():
    lex = ManualLexicon()
    lex.add(parse_entry('entry john : e = "john"'))
    with pytest.raises(NoParse, match="only e"):
        analyse(parse_tokens("john"), lex, RuleScorer())
    assert analyse(parse_tokens("john"), lex, RuleScorer(), axiom="e").count() == 1


# ---------------------------------------------------------------- REPL

def test_repl_parse_and_eval(session):
    out = text(session.handle(":parse every student read a book"))    # output both by default
    assert out.startswith("the best reading (") and f"1. 8.5  {SURFACE}  = true" in out
    assert "2. " not in out
    assert f"2. 8  {INVERSE}  = false" in text(session.handle(":next"))
    session.handle(":set k 40")
    assert "32 readings (" in text(session.handle(":parse every student read a book"))
    assert "no more readings" in text(session.handle(":next"))
    assert "no parse" in text(session.handle(":parse john john"))
    assert "no sentence" in text(session.handle(":next"))


def test_repl_statements_and_commands():
    s = Session()
    out = text(s.handle('define sleeps = {"john"}; entry john : e = "john"; '
                        "entry sleeps[pos=V] : e -> t = sleeps; rule [pos=V] -0-> [] = 1"))
    assert "entry john" in out and "rule [pos=V]" in out
    out = text(s.handle(":parse john sleeps"))
    assert "1. 1  sleeps \"john\"  = true" in out and "-0->" not in out     # no arcs by default
    assert "   2:sleeps -0-> 1:john\n" in (s.handle(":set arcs on") and text(s.handle(":parse john sleeps")))
    assert "2:sleeps -0-> 1:john  1  [pos=V] -0-> [] = 1" in (
        s.handle(":set arcs why") and text(s.handle(":parse john sleeps")))
    assert "1. 1  sleeps(john)\n" in (s.handle(":set output normal") and s.handle(":set notation logic")
                                      and text(s.handle(":parse john sleeps")))
    assert "hypothesis store" not in text(s.handle(":nodes john sleeps"))
    assert "goals: 3 (1 derivations)" in text(s.handle(":chart john sleeps"))
    assert "error" in text(s.handle("entry bad")).lower()


def test_number_variables_renames_bound_variables_only():
    from slc.parser import parse
    from usem.chart import number_variables
    t = parse("(lambda (y) forall (lambda (x) love x (lambda (x) x) y z x1))")
    assert str(number_variables(t)) == "(lambda (x2) forall (lambda (x3) love x3 (lambda (x4) x4) x2 z x1))"


def test_logic_notation():
    from slc.parser import parse
    from usem.logic import show_logic
    show = lambda src: show_logic(parse(src))
    assert show(SURFACE) == "∀x1.(student(x1) → ∃x2.(book(x2) ∧ read(x1, x2)))"
    assert show(INVERSE) == "∃x1.(book(x1) ∧ ∀x2.(student(x2) → read(x2, x1)))"
    assert show('not (exists (lambda (x) and (cat x) (gave x "mary" x)))') == "¬∃x.(cat(x) ∧ gave(x, mary, x))"
    assert show("sleeps (iota (lambda (x) cat x))") == "sleeps(ιx.cat(x))"
    assert show("implies (implies p q) (implies q r)") == "(p → q) → q → r"
    assert show("and (or p q) (not (and p q))") == "(p ∨ q) ∧ ¬(p ∧ q)"
    assert show("or (and p q) r") == "p ∧ q ∨ r"
    assert show("(lambda (P x) and (P x) (not (P x)))") == "λP.λx.(P(x) ∧ ¬P(x))"
    assert show("and p") == "and(p)"
    assert show("not (x == y)") == "¬(x = y)"


def test_implies_is_a_builtin():
    from slc.evaluator import evaluate, PRELUDE
    from slc.parser import parse
    values = [str(evaluate(parse(f"implies {p} {q}"), PRELUDE))
              for p in ("true", "false") for q in ("true", "false")]
    assert values == ["true", "false", "true", "true"]


# ---------------------------------------------------------------- DRSs

SAMPLES = Path(__file__).parent.parent
MODEL = """
define student = {"john", "mary", "sue"};
define cat = {"tom"};
define book = {"waverley", "ivanhoe"};
define lazy = {"tom", "sue"};
define sleeps = {"tom", "sue", "chiquita"};
define likes = {("john", "mary"), ("mary", "john"), ("sue", "mary"), ("tom", "mary")};
define read = {("john", "waverley"), ("mary", "ivanhoe"), ("sue", "waverley")};
define gave = {("john", "mary", "waverley")};
define farmer = {"john"};
define donkey = {"chiquita"};
define idiot = {"john"};
define owns = {("john", "chiquita")};
define beats = {("john", "chiquita")}
"""
# the same words over formulas (s = t) and over boxes (s = d)
WORDS = [
    ("student[pos=N] : e -> s", "student", "(lambda (x) cond (student x))"),
    ("cat[pos=N] : e -> s", "cat", "(lambda (x) cond (cat x))"),
    ("book[pos=N] : e -> s", "book", "(lambda (x) cond (book x))"),
    ("lazy[pos=A, mod=yes] : (e -> s) -> e -> s", "(lambda (P x) and (lazy x) (P x))",
     "(lambda (P x) merge (cond (lazy x)) (P x))"),
    ("sleeps[pos=V] : e -> s", "sleeps", "(lambda (x) cond (sleeps x))"),
    ("likes[pos=V] : e -> e -> s", "(lambda (x y) likes x y)", "(lambda (x y) cond (likes x y))"),
    ("read[pos=V] : e -> e -> s", "(lambda (x y) read x y)", "(lambda (x y) cond (read x y))"),
    ("gave[pos=V] : e -> e -> e -> s", "(lambda (x y z) gave x y z)",
     "(lambda (x y z) cond (gave x y z))"),
    ("every[pos=DET] : (e -> s) -> (e -> s) -> s",
     "(lambda (P Q) forall (lambda (x) implies (P x) (Q x)))", "(lambda (P Q) imp P Q)"),
    ("a[pos=DET] : (e -> s) -> (e -> s) -> s",
     "(lambda (P Q) exists (lambda (x) and (P x) (Q x)))",
     "(lambda (P Q) new (lambda (x) merge (P x) (Q x)))"),
    ("no[pos=DET] : (e -> s) -> (e -> s) -> s",
     "(lambda (P Q) not (exists (lambda (x) and (P x) (Q x))))",
     "(lambda (P Q) neg (new (lambda (x) merge (P x) (Q x))))"),
    ("everyone[pos=QP] : (e -> s) -> s", "(lambda (Q) forall (lambda (x) implies (student x) (Q x)))",
     "(lambda (Q) imp (lambda (x) cond (student x)) Q)"),
    ("someone[pos=QP] : (e -> s) -> s", "(lambda (Q) exists (lambda (x) and (student x) (Q x)))",
     "(lambda (Q) new (lambda (x) merge (cond (student x)) (Q x)))"),
    ("does[pos=AUX] : (e -> s) -> e -> s", "(lambda (P x) P x)", "(lambda (P x) P x)"),
    ("not[pos=NEG, neg=yes] : (e -> s) -> e -> s", "(lambda (P x) not (P x))",
     "(lambda (P x) neg (P x))"),
]
SENTENCES = ["john sleeps", "mary likes john", "every student read a book",
             "a[case=acc] book every[case=nom] student read", "no student sleeps",
             "every student gave mary a book", "everyone likes someone", "a lazy cat sleeps",
             "john does not sleep[lemma=sleeps]"]


def _session(*files):
    s = Session()
    for f in files:
        assert "error" not in text(s.load(str(SAMPLES / f)))
    return s


def _words(over):
    """WORDS over t or d, with two names, the model above and the rules of
    sample.usem."""
    s = Session()
    for stmt in split_statements((SAMPLES / "sample.usem").read_text()):
        if stmt.startswith("rule"):                 # its model is large: use the one above
            s.handle(stmt)
    for typed, formula, box in WORDS:
        form, typ = typed.split(" : ")
        src = f"entry {form} : {typ.replace('s', over)} = {formula if over == 't' else box}"
        assert "error" not in text(s.handle(src)), src
    for name in ("john", "mary"):
        if over == "t":
            src = f'entry {name}[pos=PN] : e = "{name}"'
        else:
            src = (f'entry {name}[pos=PN] : (e -> d) -> d = (lambda (Q) pre (lambda (x) '
                   f'merge (cond (x == coref)) (cond (x == "{name}"))) Q)')
        s.handle(src)
    s.handle(MODEL)
    s.handle(f"axiom {over}")
    return s


def test_drs_readout_display_and_translation():
    from slc.parser import parse
    from usem.chart import number_variables
    from usem.drs import Box, Imp, Pred, to_box, to_fol, show_linear, show_box
    surface = to_box(parse("imp (lambda (x) cond (student x)) "
                           "(lambda (y) new (lambda (z) merge (cond (book z)) (cond (read y z))))"))
    inverse = to_box(parse("new (lambda (x) merge (cond (book x)) "
                           "(imp (lambda (y) cond (student y)) (lambda (z) cond (read z x))))"))
    assert show_linear(surface) == "[ | [x1 | student(x1)] ⇒ [x2 | book(x2), read(x1, x2)]]"
    assert show_linear(inverse) == "[x1 | book(x1), [x2 | student(x2)] ⇒ [ | read(x2, x1)]]"
    assert str(number_variables(to_fol(surface))) == SURFACE
    assert str(number_variables(to_fol(inverse))) == INVERSE
    assert isinstance(surface.conds[0], Imp) and surface.conds[0].ante.refs == ("x1",)
    lines = show_box(inverse)
    assert lines[1].startswith("│ x1") and any("⇒" in l for l in lines)
    # avoided names, non-DRS terms, and simultaneous renaming
    import pytest
    from usem.drs import DRSError
    with pytest.raises(DRSError):
        to_box(parse("new P"))
    assert to_box(parse("new (lambda (x) cond (P x))"), taken={"x1"}).refs == ("x2",)
    assert Box(("x1", "x2"), (Pred(parse("r x1 x2")),)).rename({"x1": "x2", "x2": "x3"}) == \
        Box(("x2", "x3"), (Pred(parse("r x2 x3")),))


def test_drs_lexicon_agrees_with_the_first_order_lexicon():
    # same readings, same scores, same truth values in the model; names are
    # quantifiers over d (they presuppose their referent), so sentences with
    # names have more derivations, but the same truth values
    fol, drs = _words("t"), _words("d")
    assert drs.axiom == Atom("d")
    from slc.evaluator import evaluate
    from usem.discourse import read_unit
    from usem.drs import to_fol
    for sent in SENTENCES:
        a = analyse(parse_tokens(sent), fol.lexicon, fol.scorer)
        b = analyse(parse_tokens(sent), drs.lexicon, drs.scorer, axiom="d")
        va = sorted((r.score, str(evaluate(r.term, fol.slc.env))) for r in a.readings(1000))
        vb = sorted((r.score, str(evaluate(to_fol(read_unit(r, "1").box), drs.slc.env)))
                    for r in b.readings(1000))
        if any(n.features.get("pos") == "PN" for f in b.forests for n in f.nodes):
            assert a.count() <= b.count() and va[-1][1] == vb[-1][1], sent
            assert {v for _, v in va} == {v for _, v in vb}, sent
        else:
            assert va == vb, sent


def test_formulas_of_the_best_readings():
    s = _words("t")
    s.handle("entry the[pos=DET] : (e -> t) -> e = iota")
    best = lambda sent: str(analyse(parse_tokens(sent), s.lexicon, s.scorer).readings(1)[0].term)
    assert best("mary likes john") == 'likes "mary" "john"'
    assert best("the cat sleeps") == "sleeps (iota (lambda (x1) cat x1))"
    assert best("no student sleeps") == "not (exists (lambda (x1) and (student x1) (sleeps x1)))"
    assert best("every student gave mary a book").endswith('(gave x1 "mary" x2))))')


def test_repl_drs_and_discourse():
    s = _drs()
    s.handle(":set drs box")
    out = text(s.handle(":parse every student read a book"))
    assert "1. 5.5  = true\n   ┌" in out
    s.handle(":set drs linear")
    assert "[ | [x1 | student(x1)] ⇒ [x2 | book(x2), read(x1, x2)]]  = true" in \
        text(s.handle(":parse every student read a book"))
    s.handle(":set drs term")
    assert "cond (sleeps x2))  = false" in text(s.handle(":parse john sleeps"))
    s.handle(":set drs linear")
    s.handle(":tell a student read a book")
    out = text(s.handle(":tell every student likes mary"))
    # the best reading would make the context false: :tell prefers a true one
    assert ("context: 2 sentences  [x1 x2 x3 | student(x1), book(x2), read(x1, x2), x3 = mary, "
            "[x4 | likes(x3, x4)] ⇒ [ | student(x4)]]  = true") in out
    assert "πctx  context: 2 sentences" in text(s.handle(":units ctx"))
    assert "πctx  context: 2 sentences" in text(s.handle(":units"))
    s.handle(":units clear")
    assert "context: 0 sentences  [ | ]  = true" in text(s.handle(":units ctx"))
    assert "unknown command :context" in text(s.handle(":context"))
    s.handle("axiom t")
    assert "not a DRS" in text(s.handle(":tell john sleeps")) or "no parse" in text(s.handle(":tell john sleeps"))


def test_russellian_the():
    s = _drs()
    s.handle("entry russell[pos=DET, num=sg] : (e -> d) -> (e -> d) -> d = (lambda (P Q) new "
             "(lambda (x) merge (P x) (merge (imp P (lambda (y) cond (y == x))) (Q x))))")
    out = text(s.handle(":parse russell cat sleeps"))
    assert "1. 2  [x1 | cat(x1), [x2 | cat(x2)] ⇒ [ | x2 = x1], sleeps(x1)]  = true" in out
    best = text(s.handle(":parse russell student sleeps")).split("\n")[1]
    assert best.endswith("= false")                   # three students: no unique one


# ---------------------------------------------------------------- presuppositions

def _best(s, sentence):
    """The box of the best reading, as printed."""
    out = text(s.handle(":parse " + sentence))
    return next(l for l in out.split("\n") if l.startswith("1. ")).split("  ", 1)[1]


def _drs():
    """Exercise 8 of the tutorial (no events), with a few more words and the
    model above."""
    s = _session("tutorial/ex8.usem")
    out = s.handle("""
        entry cat[pos=N] : e -> d = (lambda (x) cond (cat x));
        entry idiot[pos=N] : e -> d = (lambda (x) cond (idiot x));
        entry read[pos=V] : e -> e -> d = (lambda (x y) cond (read x y));
        entry beats[pos=V] : e -> e -> d = (lambda (x y) cond (beats x y));
        entry sleep[pos=V] : e -> d = (lambda (x) cond (sleeps x));
        entry like[pos=V] : e -> e -> d = (lambda (x y) cond (likes x y));
        entry does[pos=AUX] : (e -> d) -> e -> d = (lambda (P x) P x);
        entry not[pos=NEG, neg=yes] : (e -> d) -> e -> d = (lambda (P x) neg (P x));
        rule [pos=V] -0-> [kind=hyp, neg=yes] = 4;
        rule [pos=NEG] -0-> [pos=DET] {dir=right} = 7;
        rule [pos=AUX] -0-> [pos=NEG] {dir=right, dist=1} = 1;""" + MODEL)
    assert "error" not in text(out)
    s.handle(":set drs linear")
    return s


def test_definites_and_names_are_accommodated_in_the_main_box():
    s = _drs()
    assert _best(s, "the cat sleeps") == "[x1 | cat(x1), sleeps(x1)]  = true"
    assert _best(s, "every student likes the cat") == \
        "[x1 | cat(x1), [x2 | student(x2)] ⇒ [ | likes(x2, x1)]]  = false"
    assert _best(s, "john does not sleep") == "[x1 | x1 = john, ¬[ | sleeps(x1)]]  = true"
    assert _best(s, "the cat does not sleep") == "[x1 | cat(x1), ¬[ | sleeps(x1)]]  = false"


def test_bound_definite_across_units_and_out_of_a_negation():
    s = _drs()
    s.handle(":parse john owns a donkey")
    assert _best(s, "the[coref=1.4] donkey sleeps") == \
        "[x1 | x1 = ?p1, donkey(x1), sleeps(x1)]  (open: ?p1 → π1.4)"
    assert ("[x1 x2 x3 | x1 = john, donkey(x2), owns(x1, x2), x3 = x2, donkey(x3), sleeps(x3)]"
            "  = true") in text(s.handle(":merge 1 2"))
    s.handle(":units clear")
    s.handle(":parse john sleeps")
    s.handle(":parse mary does not like the[coref=1.1] idiot")
    out = text(s.handle(":merge 1 2"))
    assert "idiot(x3)" in out and "¬[ | likes(x2, x3)]" in out       # escapes the negation


def test_binding_and_intermediate_accommodation_in_an_implication():
    s = _drs()
    assert _best(s, "every farmer who owns a donkey beats the[coref=.6] donkey") == (
        "[ | [x1 x2 x3 | farmer(x1), donkey(x2), owns(x1, x2), x3 = x2, donkey(x3)] ⇒ "
        "[ | beats(x1, x3)]]  = true")
    assert _best(s, "every farmer likes the donkey who likes him[coref=.1]") == (
        "[ | [x1 x2 x3 | farmer(x1), x2 = x1, donkey(x3), likes(x3, x2)] ⇒ "
        "[ | likes(x1, x3)]]  = true")
    assert _best(s, "every farmer beats his[coref=.1] donkey") == (
        "[ | [x1 x2 x3 | farmer(x1), x2 = x1, donkey(x3), owns(x2, x3)] ⇒ "
        "[ | beats(x1, x3)]]  = true")


def test_definite_with_an_inaccessible_antecedent():
    s = _drs()
    s.handle(":parse every farmer owns a donkey")
    s.handle(":parse the[coref=1.5] donkey sleeps")
    assert "is not accessible" in text(s.handle(":merge 1 2"))


def test_a_definite_as_the_antecedent_of_another():
    s = _drs()
    assert _best(s, "the farmer beats his[coref=.1] donkey") == (
        "[x1 x2 x3 | farmer(x1), x2 = x1, donkey(x3), owns(x2, x3), beats(x1, x3)]  = true")
    # the antecedent may come later, and lands first
    assert "x2 = x1" in _best(s, "the[coref=.4] idiot beats the donkey")


def test_coref_is_checked():
    s = _drs()
    assert "has no antecedent" in text(s.handle(":parse this donkey sleeps"))
    assert "has no antecedent" in text(s.handle(":parse his donkey sleeps"))
    assert "does not take an antecedent" in text(s.handle(":parse the donkey[coref=1.4] sleeps"))
    assert "its own antecedent" in text(s.handle(":parse the[coref=.2] donkey sleeps"))


def test_readings_with_the_same_box_are_listed_once():
    from usem.discourse import read_unit
    from usem.drs import canonical, to_box
    from slc.parser import parse
    s = _drs()
    an = analyse(parse_tokens("every student likes the cat"), s.lexicon, s.scorer, axiom="d")
    boxes = [canonical(read_unit(r, "1").box) for r in an.readings(100)]
    assert len(boxes) == 32 and len(set(boxes)) == 12
    assert boxes.count(boxes[0]) == 3
    s.handle(":set k 5")
    out = text(s.handle(":parse the cat sleeps"))
    assert "(1 reading skipped: same box as a better one)" in out and "\n2. " not in out
    c = lambda t: canonical(to_box(parse(t)))
    assert c("new (lambda (x) new (lambda (y) merge (cond (r x y)) (cond (p x))))") == \
        c("new (lambda (y) new (lambda (x) merge (cond (p x)) (cond (r x y))))")
    assert c("new (lambda (x) new (lambda (y) cond (r x y)))") != \
        c("new (lambda (x) new (lambda (y) cond (r x x)))")


# ---------------------------------------------------------------- units and anaphora

def test_units_merge_and_inter_sentential_anaphora():
    s = _drs()
    assert "stored the best reading as π1" in text(s.handle(":parse john owns a donkey"))
    out = text(s.handle(":parse it[coref=1.4] sleeps"))
    assert "[x1 | x1 = ?p1, sleeps(x1)]  (open: ?p1 → π1.4)" in out
    out = text(s.handle(":merge (pi1, pi2)"))
    assert ("π3  π1 ⊕ π2  [x1 x2 x3 | x1 = john, donkey(x2), owns(x1, x2), x3 = x2, sleeps(x3)]"
            "  = true") in out
    # merge is a copy: π1 and π2 are unchanged
    units = text(s.handle(":units"))
    assert "π2  it[coref=1.4] sleeps  [x1 | x1 = ?p1, sleeps(x1)]  (open" in units
    # the converse direction does not resolve
    assert "(open: ?p1 → π1.4)" in text(s.handle(":merge π2 π1"))
    # a single unit, by its id
    one = text(s.handle(":units pi3"))
    assert one.startswith("π3  π1 ⊕ π2") and one.count("\n") == 1
    assert text(s.handle(":units 1 2")).count("π") >= 2
    assert "no unit π9" in text(s.handle(":units 9"))
    # clearing: units and context go, numbering restarts
    s.handle(":tell john owns a donkey")
    assert "units and context cleared" in text(s.handle(":units clear"))
    assert "no units" in text(s.handle(":units"))
    assert "context: 0 sentences" in text(s.handle(":units ctx"))
    assert "as π1" in text(s.handle(":parse john owns a donkey"))


def test_inaccessible_antecedent_blocks_the_merge():
    s = _drs()
    s.handle(":parse every farmer owns a donkey")
    s.handle(":parse it[coref=1.5] sleeps")
    out = text(s.handle(":merge (pi1, pi2)"))
    assert "cannot merge: ?p1 := x2 is not possible: x2 is not accessible" in out
    assert "consequent of the implication" in out
    assert "π3" not in text(s.handle(":units"))


def test_donkey_anaphora_is_resolved_at_readout():
    s = _drs()
    out = text(s.handle(":parse every farmer who owns a donkey beats it[coref=.6]"))
    assert ("1. 11  [ | [x1 x2 x3 | farmer(x1), donkey(x2), owns(x1, x2), x3 = x2] ⇒ "
            "[ | beats(x1, x3)]]  = true") in out
    assert "?p" not in out.split("\n")[1]
    out = "".join(text(s.handle(":next")) for _ in range(10))
    assert "dropped: an antecedent is not accessible" in out
    assert len(s.units) == 1                                        # :next stores nothing


def test_antecedents_names_nouns_and_missing_features():
    s = _drs()
    s.handle(":parse mary sleeps")                                  # π1, not in the context
    out = text(s.handle(":tell she[coref=1.1] likes john"))          # π2
    assert "(open: ?p1 → π1.1)" in out                              # π1 was never told
    s.handle(":units clear")
    s.handle(":tell a student read a book")                         # π1 again, student is node 2
    out = text(s.handle(":tell she[coref=1.2] likes mary"))
    assert "x3 = mary, x4 = x1, likes(x4, x3)" in out and "= true" in out
    assert "no antecedent" in text(s.handle(":parse it sleeps"))
    assert "bad antecedent" in text(s.handle(":parse it[coref=x] sleeps"))


def test_merge_with_a_name_antecedent():
    s = _drs()
    s.handle(":parse sue sleeps")
    s.handle(":parse she[coref=1.1] likes mary")
    out = text(s.handle(":merge (pi1, pi2)"))
    assert "[x1 x2 x3 | x1 = sue, sleeps(x1), x2 = mary, x3 = x1, likes(x3, x2)]  = true" in out


def test_define_function():
    s = Session()
    out = s.handle('axiom d; define lazy = {"john"}; define mod = (lambda (M P x) merge (P x) (M x));'
                   'define mod2 = (lambda (M) mod M); entry john : e = "john";'
                   'entry sleeps : e -> d = (lambda (x) cond (lazy x));'
                   'entry lazily : (e -> d) -> e -> d = mod2 (lambda (x) cond (lazy x))')
    assert not [t for c, t in out if c == "class:error"]
    assert "mod" not in str(s.lexicon.entries[-1])
    # annotated functions are still type-checked
    assert "type error" in "".join(t for _, t in s.handle("define f = (lambda (x:e) x + 1)"))
    assert "lazy(john)" in "".join(t for _, t in s.handle(":parse john sleeps lazily"))
    assert "error" in "".join(t for _, t in s.handle("define = (lambda (x) x)"))


FULL = {      # sentences of sample.usem -> the box of the best reading, its truth value
    "every student reads a book":
        ("[ | [x1 | student(x1)] ⇒ [x2 x3 | book(x2), read(x3, x1, x2), at(x3, now)]]", "true"),
    "every lazy student in paris sleeps":
        ("[x1 | x1 = paris, [x2 | student(x2), lazy(x2), in(x2, x1)] ⇒ "
         "[x3 | sleep(x3, x2), at(x3, now)]]", "true"),
    "john is in paris": ("[x1 x2 | x1 = john, x2 = paris, in(x1, x2)]", "true"),
    "sue likes a fake red book":
        ("[x1 x2 | x1 = sue, ¬[ | book(x2), red(x2)], fake(x2), likes(x1, x2)]", "true"),
    "a teacher likes john and smokes":
        ("[x1 x2 x3 | x1 = john, teacher(x2), likes(x2, x1), smoke(x3, x2), at(x3, now)]", "true"),
    "every farmer feeds his[coref=.1] donkey":
        ("[ | [x1 x2 x3 | farmer(x1), x2 = x1, donkey(x3), owns(x2, x3)] ⇒ "
         "[x4 | feed(x4, x1, x3), at(x4, now)]]", "true"),
    "every farmer who owns a donkey feeds it[coref=.6]":
        ("[ | [x1 x2 x3 | farmer(x1), donkey(x2), owns(x1, x2), x3 = x2] ⇒ "
         "[x4 | feed(x4, x1, x3), at(x4, now)]]", "true"),
    "john sleeps quietly in paris":
        ("[x1 x2 x3 | x1 = john, x2 = paris, sleep(x3, x1), in(x3, x2), quiet(x3), at(x3, now)]", "true"),
    "john never reads a book":
        ("[x1 | x1 = john, ¬[x2 x3 | book(x2), read(x3, x1, x2), at(x3, now)]]", "false"),
    "john did not sleep yesterday":
        ("[x1 x2 | x1 = john, before(x2, now), ¬[x3 | sleep(x3, x1), at(x3, yesterday), "
         "at(x3, x2)]]", "true"),
    "john is not happy": ("[x1 | x1 = john, ¬[ | happy(x1)]]", "true"),
    "sue is a former student":
        ("[x1 x2 | x1 = sue, ¬[ | student(x2)], former(x2), x1 = x2]", "true"),
    "sue gave mary a letter":
        ("[x1 x2 x3 x4 x5 | x1 = mary, x2 = sue, before(x3, now), letter(x4), "
         "give(x5, x2, x1, x4), at(x5, x3)]", "true"),
    "the green pyramid is on the red block":
        ("[x1 x2 | pyramid(x1), green(x1), block(x2), red(x2), on(x1, x2)]", "true"),
    "no pyramid is bigger than a block":
        ("[ | ¬[x1 x2 | pyramid(x1), block(x2), bigger(x1, x2)]]", "true"),
    "shrdlu put a pyramid in the box on monday":
        ("[x1 x2 x3 x4 x5 x6 | x1 = monday, box(x2), x3 = shrdlu, before(x4, now), pyramid(x5), "
         "put(x6, x3, x5), in(x5, x2), at(x6, x1), at(x6, x4)]", "true"),
    # ordinary verb forms, with and without modifiers
    "a student read a book":
        ("[x1 x2 x3 x4 | before(x1, now), student(x2), book(x3), read(x4, x2, x3), "
         "at(x4, x1)]", "true"),
    "john slept quietly in paris":
        ("[x1 x2 x3 x4 | x1 = john, before(x2, now), x3 = paris, sleep(x4, x1), in(x4, x3), "
         "quiet(x4), at(x4, x2)]", "true"),
    "a student who did not sleep smoked":
        ("[x1 x2 x3 x4 | before(x1, now), before(x2, now), student(x3), "
         "smoke(x4, x3), at(x4, x1), ¬[x5 | sleep(x5, x3), at(x5, x2)]]", "true"),
    "sue gave a letter to mary":
        ("[x1 x2 x3 x4 x5 | x1 = mary, x2 = sue, before(x3, now), letter(x4), "
         "give(x5, x2, x1, x4), at(x5, x3)]", "true"),
    # read is a past, unless the feature says otherwise
    "all students read a book":
        ("[x1 | before(x1, now), [x2 | student(x2)] ⇒ [x3 x4 | book(x3), read(x4, x2, x3), "
         "at(x4, x1)]]", "false"),
    "all students read[tense=present] a book":
        ("[ | [x1 | student(x1)] ⇒ [x2 x3 | book(x2), read(x3, x1, x2), at(x3, now)]]", "true"),
    "mary does not like john": ("[x1 x2 | x1 = mary, x2 = john, ¬[ | likes(x1, x2)]]", "true"),
}


@pytest.mark.parametrize("sentence", FULL)
def test_the_complete_sample_grammar(sentence):
    s = _session("sample.usem")
    s.handle(":set drs linear")
    box, value = FULL[sentence]
    assert _best(s, sentence) == f"{box}  = {value}"


def test_sentences_listed_in_the_sample_grammar_have_a_reading():
    src = (Path(__file__).parents[1] / "sample.usem").read_text()
    sentences = re.findall(r"^#   (:parse .*?)(?:\s{2,}.*)?$", src, re.M)
    s = _session("sample.usem")
    assert len(sentences) > 20
    for c in sentences:
        out = text(s.handle(c))
        assert "\n1. " in out and "error" not in out and "cannot evaluate" not in out, c


def test_every_verb_form_of_the_sample_grammar_can_be_used():
    s = _session("sample.usem")
    forms = [e for e in s.lexicon if e.feats.get("pos") == "V"]
    assert len(forms) > 80
    for e in forms:
        typ = str(e.type)
        subj = "john did" if typ.endswith("v -> d") else \
            "all students" if e.feats.get("num") == "pl" else "a student"
        obj = {"put": "a pyramid in the box", "give": "mary a letter"}.get(
            e.feats.get("verb"), "a book" if typ.startswith("e -> e") else "")
        out = text(s.handle(f":parse {subj} {e.form} {obj}"))
        assert "\n1. " in out, (e.form, typ)


def test_is_true_agrees_with_the_first_order_translation():
    from slc.evaluator import evaluate
    from usem.drs import is_drs, is_true, to_box, to_fol
    s = _words("d")
    n = 0
    for c in ("every student read a book", "no student sleeps", "a lazy cat sleeps",
              "everyone read a book", "someone does not sleep[lemma=sleeps]"):
        an, _ = s._analyse(c)
        for r in an.readings(6):
            if is_drs(r.term):
                box = to_box(r.term)
                assert is_true(box, s.slc.env) == evaluate(to_fol(box), s.slc.env).value
                n += 1
    assert n > 10


def test_pruning_and_unbalanced_choices_lose_no_reading():
    s = _session("sample.usem")
    for c in ("every farmer who owns a donkey feeds it", "the green pyramid is on the red block",
              "john never reads a book", "sue gave mary a letter"):
        full, pruned = s._analyse(c)[0], s._analyse(c, prune=True)[0]
        assert full.count() == pruned.count() > 0
        best = lambda an: [(r.score, str(r.term)) for r in an.readings(10)]
        assert best(full) == best(pruned)

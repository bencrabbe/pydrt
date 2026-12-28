"""The free-word-order parser: stage 1 (first order), stage 2 (quantifiers)."""
from itertools import permutations
from pathlib import Path

import pytest

from slc.evaluator import evaluate
from slc.normalize import free_vars
from slc.values import BoolVal
from usem.legacy import (parse, parse_type, compile_type, Counter, load_fragment, parse_fragment,
                    NoParse, Atom, Chart)
from usem.legacy.ftypes import CArg
from usem.legacy.__main__ import main

FRAGMENTS = Path(__file__).parent.parent / "fragments"
FORALL_EXISTS = "forall (lambda (x) implies (student x) (exists (lambda (y) and (book y) (read x y))))"
EXISTS_FORALL = "exists (lambda (y) and (book y) (forall (lambda (x) implies (student x) (read x y))))"


def frag(name):
    return load_fragment(FRAGMENTS / f"{name}.usem")


def readings(sentence, fragment, axiom="t"):
    return {str(r) for r in parse(sentence, fragment, axiom)}


# ---------------------------------------------------------------- types

def test_types():
    t = parse_type("(e_s -> t_n) -> (e_s -> t) -> t")
    assert str(t) == "(e_s -> t_n) -> (e_s -> t) -> t"
    assert parse_type("e_o").base == "e"
    for bad in ["", "e ->", "(e", "e e", "-> t"]:
        with pytest.raises(ValueError):
            parse_type(bad)


def test_first_order_types_compile_to_themselves():
    ctype, hyps = compile_type(parse_type("e_o -> e_s -> t"), Counter(3))
    assert str(ctype) == "e_o -> e_s -> t" and hyps == []


def test_compilation_excises_higher_order_arguments():
    ctype, hyps = compile_type(parse_type("(e_s -> t_n) -> (e_s -> t) -> t"), Counter(1))
    assert str(ctype) == "t_n<1> -> t<2> -> t"
    assert [(h.index, h.var, str(h.type)) for h in hyps] == [(1, "h1", "e_s"), (2, "h2", "e_s")]
    # several hypotheses for one argument, abstracted over in order
    ctype, hyps = compile_type(parse_type("(e -> e -> t) -> t"), Counter(0))
    assert str(ctype) == "t<0,1> -> t" and ctype.args[0].hyps == ((0, "h0"), (1, "h1"))
    # deeper types: the hypothesis is compiled too
    ctype, hyps = compile_type(parse_type("(((e -> t) -> t) -> t) -> t"), Counter(0))
    assert str(ctype) == "t<0> -> t"
    assert [str(h.type) for h in hyps] == ["t<1> -> t", "e"]


# ---------------------------------------------------------------- stage 1

def test_labels_fix_the_roles():
    f = frag("names")
    for words in permutations(["john", "reads", "mary"]):
        assert readings(" ".join(words), f) == {'read "john" "mary"'}
    [r] = parse("john reads mary", f)
    assert evaluate(r.normal, f.env()) == BoolVal(True)


def test_without_labels_both_roles():
    f = frag("names_unlabelled")
    assert readings("john reads mary", f) == {'read "john" "mary"', 'read "mary" "john"'}


def test_linearity():
    f = frag("names")
    with pytest.raises(NoParse):
        parse("john reads", f)                 # a resource missing
    with pytest.raises(NoParse):
        parse("john john reads mary", f)       # one too many
    with pytest.raises(NoParse, match="not in the lexicon: bill"):
        parse("bill reads mary", f)


def test_other_axioms():
    f = frag("names")
    assert readings("john", f, "e_s") == {'"john"'}
    with pytest.raises(NoParse, match="gives only e_s -> t"):
        parse("reads mary", f)
    with pytest.raises(ValueError, match="must be an atom"):
        parse("john", f, "e -> t")


# ---------------------------------------------------------------- stage 2

def test_two_scope_readings():
    f = frag("quantifiers")
    env = f.env()
    for words in permutations(["every", "student", "read", "a", "book"]):
        rs = parse(" ".join(words), f)
        assert {str(r) for r in rs} == {FORALL_EXISTS, EXISTS_FORALL}
    values = {str(r): evaluate(r.normal, env) for r in rs}
    assert values == {FORALL_EXISTS: BoolVal(True), EXISTS_FORALL: BoolVal(False)}


def test_readings_are_closed():
    # every hypothesis is abstracted over: no h variable is left free
    f = frag("quantifiers")
    for r in parse("every student read a book", f):
        assert free_vars(r.normal) <= {"forall", "exists", "and", "or", "not", "implies",
                                       "student", "book", "read"}


def test_quantifiers_and_names():
    f = frag("quantifiers")
    assert readings("john read a book", f) == {
        'exists (lambda (y) and (book y) (read "john" y))'}
    assert readings("waverley every student read", f) == {
        'forall (lambda (x) implies (student x) (read x "waverley"))'}
    with pytest.raises(NoParse):
        parse("every book read", f)        # 'every' is nominative, 'book' accusative


def test_ill_scoped_combination_is_blocked():
    f = frag("quantifiers")
    every, student = f.lookup("every")[0], f.lookup("student")[0]
    chart = Chart([every, student])         # every = 0, student = 1, hypotheses 2 (restrictor), 3 (scope)
    chart.run()
    keys = {(tuple(sorted(s)), str(t)) for s, t in chart.items}
    assert ((0, 1, 2), "t<3> -> t") in keys          # restrictor built from its own hypothesis
    assert ((1, 3), "t_n") in keys                    # student applied to the scope hypothesis...
    assert ((0, 1, 3), "t<3> -> t") not in keys       # ...cannot be the restrictor: α = {2} ⊄ {1, 3}


def test_alpha_condition_is_needed(monkeypatch):
    # without α ⊆ ψ, hypotheses escape their binders: readings with free variables
    monkeypatch.setattr(CArg, "alpha", property(lambda self: frozenset()))
    f = frag("quantifiers")
    rs = parse("every student read a book", f)
    assert any(v.startswith("h") for r in rs for v in free_vars(r.normal))


def test_without_noun_label_nouns_become_scopes():
    rs = readings("every student read a book", frag("quantifiers_no_tn"))
    assert {FORALL_EXISTS, EXISTS_FORALL} < rs and len(rs) == 8
    assert "forall (lambda (x) implies (read x \"waverley\") (student x))" in \
        readings("every student read waverley", frag("quantifiers_no_tn"))


def test_higher_order_hypothesis():
    # a word taking a generalized quantifier: its hypothesis is a functor (e -> t)
    f = parse_fragment("""
        somebody : (e -> t) -> t = (lambda (P) exists P);
        walks : e -> t = walks;
        say : ((e -> t) -> t) -> t = (lambda (G) G walks)
    """)
    # two derivations (say over somebody, somebody over say), one normal form,
    # η-equivalent to exists walks
    assert readings("say somebody", f) == {"exists (lambda (h3) walks h3)"}


def test_cli(capsys):
    main([str(FRAGMENTS / "quantifiers.usem"), "every", "student", "read", "a", "book", "--eval"])
    out = capsys.readouterr().out
    assert f"{FORALL_EXISTS}  = true" in out and f"{EXISTS_FORALL}  = false" in out
    main([str(FRAGMENTS / "names.usem"), "john", "--axiom", "e_s"])
    assert capsys.readouterr().out == '1. "john"\n'

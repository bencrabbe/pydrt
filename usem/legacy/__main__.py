"""List the readings of sentences with the free-word-order parser.

    python -m usem FRAGMENT "every student read a book"
    python -m usem FRAGMENT                  # one sentence per line, Ctrl-D to quit

Options: --axiom ATOM (default t), --derivations, --eval (truth values in
the fragment's model).
"""
import argparse
import sys

from slc.evaluator import evaluate, EvalError
from slc.env import UnboundVariable

from .lexicon import load_fragment
from .chart import parse, NoParse
from .ftypes import TypeSyntaxError


def show(sentence, fragment, env, args):
    try:
        readings = parse(sentence, fragment, args.axiom)
    except NoParse as e:
        print(f"no parse: {e}")
        return
    for n, r in enumerate(readings, 1):
        line = f"{n}. {r}"
        if args.eval:
            try:
                line += f"  = {evaluate(r.normal, env)}"
            except (EvalError, UnboundVariable) as e:
                line += f"  (cannot evaluate: {e})"
        print(line)
        if args.derivations:
            print(f"   {r.derivation}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m usem",
                                 description="Free-word-order parsing (Hepple 1996).")
    ap.add_argument("fragment", help="a .usem fragment, e.g. usem/fragments/quantifiers.usem")
    ap.add_argument("sentence", nargs="*", help="the sentence (read from stdin if omitted)")
    ap.add_argument("--axiom", default="t", help="the goal type, an atom (default: t)")
    ap.add_argument("--derivations", action="store_true", help="show how each reading is built")
    ap.add_argument("--eval", action="store_true", help="evaluate each reading in the model")
    args = ap.parse_args(argv)
    try:
        fragment = load_fragment(args.fragment)
    except (OSError, ValueError) as e:
        ap.error(f"cannot load {args.fragment}: {e}")
    env = fragment.env() if args.eval else None
    if args.sentence:
        show(" ".join(args.sentence), fragment, env, args)
        return
    interactive = sys.stdin.isatty()
    while True:
        try:
            line = input("usem> " if interactive else "")
        except EOFError:
            return
        if line.strip():
            if not interactive:
                print(f"> {line.strip()}")
            show(line, fragment, env, args)


if __name__ == "__main__":
    main()

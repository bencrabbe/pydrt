"""slc: a simply typed lambda calculus for teaching.

Step 1: syntax, environments and an environment-based evaluator.
Step 2: the type checker (typechecker.py).
"""
from .syntax import *  # noqa: F401,F403
from .env import Env, EMPTY, UnboundVariable
from .values import Value, IntVal, BoolVal, EntVal, FunVal, Closure, Relation, Builtin
from .evaluator import evaluate, execute, apply, EvalError, PRELUDE, Model, make_prelude
from .parser import parse, parse_program, ParseError
from .typechecker import check, check_program, TypeCheckError, PRELUDE_TYPES


def run(src: str, typed: bool = True):
    """Parse and run a program (definitions, then a term), and return the
    value of its final term. With typed=True (the default) the program is
    type-checked first: every lambda must be annotated, and an ill-typed
    program raises TypeCheckError before anything is evaluated."""
    program = parse_program(src)
    if typed:
        check_program(program)
    value, _ = execute(program)
    return value

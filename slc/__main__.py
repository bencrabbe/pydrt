"""python -m slc   starts the REPL (see repl.py).

    python -m slc --axiom NP     parse with NP as the grammar's axiom (default S)
    python -m slc --any-axiom    accept any category spanning the input (debugging)
"""
from .repl import main

if __name__ == "__main__":
    main()

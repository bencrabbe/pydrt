"""The tutorial (doc/tutorial.tex) is run: its drterm sessions are replayed and
compared with what is printed, and its grammar extracts must be in the files."""

import re
from pathlib import Path

import pytest

from usem.drterm import Session

ROOT = Path(__file__).resolve().parent.parent
TEX = (ROOT / "doc" / "tutorial.tex").read_text(encoding="utf-8")
# [(name of the exercise's file or "empty", text up to the next exercise)]
PARTS = re.findall(r"^% session: (\w+)\n(.*?)(?=^% session: |\Z)", TEX, re.M | re.S)


def file_of(name):
    return ROOT / "sample.usem" if name == "sample" else ROOT / "tutorial" / f"{name}.usem"


def blocks(env, text):
    return re.findall(rf"\\begin\{{{env}\}}\n(.*?)\n\\end\{{{env}\}}", text, re.S)


def test_all_exercises_are_there():
    assert [n for n, _ in PARTS] == ["empty", "ex2", "ex3", "ex4", "ex5", "ex6", "ex7", "ex8", "ex9", "ex10", "ex11", "sample"]


@pytest.mark.parametrize("name,text", PARTS, ids=[n for n, _ in PARTS])
def test_sessions(name, text):
    session = Session()
    if name != "empty":
        session.load(str(file_of(name)))
    for block in blocks("repl", text):
        printed = []
        for line in block.split("\n"):
            if line.startswith(session.prompt):
                out = "".join(t for _, t in session.handle(line[len(session.prompt):])).rstrip("\n")
                printed.append(line)
                printed += [l.rstrip() for l in out.split("\n")] if out else []
        assert "\n".join(printed) == block


@pytest.mark.parametrize("name,text", PARTS[1:], ids=[n for n, _ in PARTS[1:]])
def test_grammar_extracts(name, text):
    def statements(source):
        source = re.sub(r"#.*", "", source)
        return {" ".join(s.split()) for s in source.split(";") if s.strip()}

    file = statements(file_of(name).read_text(encoding="utf-8"))
    for block in blocks("grammar", text):
        assert statements(block) <= file


@pytest.mark.parametrize("n", range(1, 12))
def test_files_load(n):
    Session().load(str(ROOT / "tutorial" / f"ex{n}.usem"))


def test_the_answers_of_the_final_test():
    text = dict(PARTS)["ex11"]
    answers = re.findall(r"& \\emph\{(.*?)\} & (true|false)", text)
    questions = re.findall(r"& \\emph\{(.*?)\}\\\\", text)
    assert [q for q, _ in answers] == questions and len(questions) == 18
    session = Session()
    session.load(str(file_of("ex11")))
    session.handle(":set output eval")
    session.handle(":set k 1")
    for sentence, value in answers:
        out = "".join(t for _, t in session.handle(f":parse {sentence}"))
        assert re.search(r"^1\. .*= (\w+)", out, re.M)[1] == value, sentence

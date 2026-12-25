"""`realeval make`: tasks from files, kept only when they hold."""
import json

import pytest
from typer.testing import CliRunner

from realeval import cli, make, runner

PASSAGE = "The billing service listens on port 7443.\nIt is owned by the Falcon team and restarts nightly."
GOOD = {"question": "Which port does billing use?", "answer": "7443", "quote": "listens on port 7443", "wrong": "8443"}


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def run(*args):
    r = CliRunner().invoke(cli.app, ["make", *map(str, args)])
    return r.exit_code, r.output


@pytest.fixture
def model(monkeypatch):
    """A drafting model that knows the passage: answers what is there, abstains otherwise."""
    calls = []

    def caller(m, d, client):
        def call(system, user, seed):
            calls.append(user)
            if system == make.DRAFT:
                return json.dumps({"tasks": [GOOD, GOOD | {"quote": "uses port 7443"}]})
            return "Answer: 7443" if "7443" in user else "I don't know."
        return call
    monkeypatch.setitem(runner.CALLERS, "vllm", caller)
    return calls


def test_check():
    assert make.check(GOOD, PASSAGE) == {"input": f"{PASSAGE}\n\n{GOOD['question']}", "answer": "7443", "match": "contains",
                                         "decisive": ["listens on port 7443"], "wrong": "8443"}
    assert "wrong" not in make.check(GOOD | {"wrong": "7443"}, PASSAGE)
    for bad in ({"quote": "uses port 7443"}, {"quote": "The billing service"}, {"answer": ""},
                {"question": "Is it 7443?"}):
        assert make.check(GOOD | bad, PASSAGE) is None, bad
    assert make.check(GOOD, PASSAGE + "\nSee also :7443.") is None  # answerable without the quote
    assert make.check("junk", PASSAGE) is None


def test_quote_without_its_markdown():
    text = "Harbor is the right **runner** and\n`task format`, so use it."
    assert make.locate("the right runner and task format", text) == "the right **runner** and\n`task format"
    assert make.locate("the right format", text) is None


def test_holds():
    task = make.check(GOOD, PASSAGE)
    assert make.holds(task, lambda s, u: "Answer: 7443" if "7443" in u else "I don't know.")
    assert not make.holds(task, lambda s, u: "Answer: 7443")  # guessable without the quote
    assert not make.holds(task, lambda s, u: "I don't know.")


def test_from_files_then_continue(model, tmp_path):
    docs, out = tmp_path / "docs", tmp_path / "t.jsonl"
    (docs / ".git").mkdir(parents=True)
    (docs / ".git" / "config").write_text(PASSAGE)
    (docs / "a.md").write_text(PASSAGE)
    (docs / "b.bin").write_bytes(b"\xff\xfe\x00")
    code, text = run(docs, "--with", "vllm:x", "--out", out)
    assert code == 0 and "1 tasks added; 2 were drafted" in text and "1 files skipped" in text
    assert [x["source"] for x in lines(out)] == ["a.md"]
    n = len(model)
    assert run(docs, "--with", "vllm:x", "--out", out)[0] == 0
    assert len(model) == n and len(lines(out)) == 1


def test_csv(tmp_path):
    src, out = tmp_path / "q.csv", tmp_path / "t.jsonl"
    src.write_text('input,answer,wrong\n"Capital of France, please?",Paris,Lyon\nWho?,null,\nUnlabelled,,\n'
                   'Ticket,"{""intent"": ""late""}",\n')
    out.write_text('{"input": "mine", "answer": "1"}')  # no newline at the end
    code, text = run(src, "--out", out)
    assert code == 0 and "3 tasks added, 1 rows skipped" in text
    assert lines(out)[1:] == [{"input": "Capital of France, please?", "answer": "Paris", "wrong": "Lyon"},
                              {"input": "Who?", "answer": None}, {"input": "Ticket", "answer": {"intent": "late"}}]
    assert "0 tasks added" in run(src, "--out", out)[1] and len(lines(out)) == 4


def test_passages_keep_all_text():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(20)) + "\n\n" + "\n".join(f"log line {i}" for i in range(400))
    got = list(make.passages(text))
    assert all(len(p) <= make.PASSAGE + 10 for p in got)
    assert "".join("".join(got).split()) == "".join(text.split())


def test_errors(tmp_path):
    (tmp_path / "a.md").write_text(PASSAGE)
    code, out = run(tmp_path / "a.md", "--out", tmp_path / "t.jsonl")
    assert code == 2 and "--with" in out
    code, out = run(tmp_path / "a.md", "--with", "vllm:x@http://localhost:9", "--out", tmp_path / "t.jsonl")
    assert code == 2 and "no reply from vllm:x" in out


@pytest.mark.parametrize("question, answer, kept", [
    ("Which port does billing use?", "7443", True), ("On what date was the rule set?", "7443", True),
    ("What is the purpose of the port?", "7443", False), ("What happens on start?", "7443", False),
    ("Under what condition does it start?", "7443", False), ("Which is one of the ports?", "7443", False),
    ("Which port does it use?", "the billing service listens on port 7443", False),
    ("When is it on?", "a.port == 7443", False), ("Which call opens it?", "open(7443)", False)])
def test_only_gradable_drafts_are_kept(question, answer, kept):
    passage = f"Notes about the service.\n{answer}\nNothing else."
    assert bool(make.check({"question": question, "answer": answer, "quote": answer, "wrong": "x"}, passage)) is kept

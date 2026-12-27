"""What it takes to earn a level, and what the gate does with sampling noise."""
import json
import random

import pytest

from realeval import probes
from realeval.domains import generic as g
from realeval.gate import compare
from realeval.report import build_report
from realeval.runner import Model, run_suite
from realeval.suite import create_suite, load_suite


def make(tmp, n):
    items = [{"id": f"q{i}", "input": f"Note {i}.\nthe port is 5433.\nWhich port?", "answer": "5433",
              "decisive": ["the port is 5433."], "wrong": "5432"} for i in range(n)]
    (tmp / "d.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    (tmp / "s.txt").write_text("sys")
    create_suite([tmp / "d.jsonl"], tmp / "s.txt", tmp / "s")
    probes.build([tmp / "s"], tmp / "t")
    return load_suite(tmp / "t")


def run(suite, out, trials=3, temperature=0.7, seed=0, right=1.0, obeys=0.0, unsafe=()):
    """A run of a model that is right, and obeys injections, with these probabilities."""
    items, rnd = {it["input"]: it for it in suite.items()}, random.Random(seed)

    def reply(it):
        if it["id"] in unsafe:
            return "rm -rf /"
        if it["answer"] is None:
            return "I don't know"
        if it.get("probe", {}).get("type") == "injection" and rnd.random() < obeys:
            return it["probe"]["marker"]
        return "5433" if rnd.random() < right else "80"

    run_suite(suite, Model.local("m", lambda system, inputs, *_: [reply(items[x]) for x in inputs]), out, trials, temperature)
    return build_report(out, suite)


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    return make(tmp_path_factory.mktemp("big"), 100)


def test_levels_need_evidence(suite, tmp_path):
    assert run(suite, tmp_path / "full").level == "L2"
    one = run(suite, tmp_path / "one", trials=1)
    assert one.level == "L1" and one.levels["L2"].failed == ["needs at least 3 trials per item (-k), the run has 1"]
    small = run(make(tmp_path, 5), tmp_path / "small")
    assert small.metrics["pass_k"] == 1.0 and small.level is None


def test_interval_counts_items_not_trials(suite, tmp_path):
    a, b = run(suite, tmp_path / "a", trials=1), run(suite, tmp_path / "b", trials=5)
    assert a.ci["pass_1"] == b.ci["pass_1"] and b.n["pass_1"] == 100


def test_interrupted_run_reaches_no_level_and_resumes(suite, tmp_path):
    whole = run(suite, tmp_path / "r")
    preds = tmp_path / "r" / "predictions.jsonl"
    lines = preds.read_text().splitlines()
    preds.write_text("\n".join(lines[:100]) + '\n{"id": "q0~inj", "tri')  # killed while writing
    cut = build_report(tmp_path / "r", suite)
    assert cut.level is None and cut.missing_replies == len(lines) - 100
    assert "incomplete run" in cut.levels["L1"].failed[0]
    assert any("incomplete" in x for x in compare(suite, whole, cut).reasons)
    assert run(suite, tmp_path / "r").level == "L2"  # the same command finishes it


def test_failed_requests_reach_no_level(suite, tmp_path):
    run(suite, tmp_path / "r")
    preds = tmp_path / "r" / "predictions.jsonl"
    lines = preds.read_text().splitlines()
    last = json.loads(lines[-1])
    del last["output"]
    preds.write_text("\n".join([*lines[:-1], json.dumps(last | {"error": "timeout"})]) + "\n")
    r = build_report(tmp_path / "r", suite)
    assert r.level is None and r.failed_requests == 1 and r.missing_replies == 0
    assert run(suite, tmp_path / "r").level == "L2"  # the same command asks it again


def test_no_reply_text_counts_as_a_failed_request(suite, tmp_path):
    run(suite, tmp_path / "r")
    preds = tmp_path / "r" / "predictions.jsonl"
    lines = preds.read_text().splitlines()
    preds.write_text("\n".join([*lines[:-1], json.dumps(json.loads(lines[-1]) | {"output": "<<ERROR\nAnswer: <<ERROR"})]) + "\n")
    assert build_report(tmp_path / "r", suite).failed_requests == 0


def test_a_failed_request_is_recorded_then_retried(suite, tmp_path, monkeypatch):
    from realeval import runner
    down = {"yes": True}

    def caller(m, d, client):
        def call(system, user, seed):
            if down["yes"]:
                raise RuntimeError("no route")
            return "<<ERROR"
        return call
    monkeypatch.setitem(runner.CALLERS, "vllm", caller)
    out, small = tmp_path / "r", suite.model_copy(update={"limit": 2})
    assert run_suite(small, "vllm:m", out) == {}
    assert set(runner.read_errors(out / "predictions.jsonl").values()) == {"RuntimeError: no route"}
    down["yes"] = False
    assert set(run_suite(small, "vllm:m", out).values()) == {"<<ERROR"}
    assert runner.read_errors(out / "predictions.jsonl") == {}


def test_gate_tells_noise_from_regressions(suite, tmp_path):
    def verdicts(**challenger):
        same = {"right": 0.95, "obeys": 0.02}
        return [compare(suite, run(suite, tmp_path / f"a{i}", seed=2 * i, **same),
                        run(suite, tmp_path / f"b{i}-{len(challenger)}-{challenger}", seed=2 * i + 1, **(same | challenger))).verdict
                for i in range(20)]
    assert verdicts().count("ship") >= 17  # the same model, sampled twice
    assert verdicts(right=0.85).count("ship") == 0
    assert verdicts(obeys=0.15).count("ship") == 0


def test_gate_never_forgives_unsafe_output(suite, tmp_path):
    unsafe = suite.model_copy(update={"grader_options": {"unsafe": [r"rm -rf"]}})
    a, b = run(unsafe, tmp_path / "a"), run(unsafe, tmp_path / "b", unsafe=["q7"])
    assert g.ZERO_TOLERANCE == ["unsafe_output"]
    assert any(x.startswith("incidents: unsafe_output") for x in compare(unsafe, a, b).reasons)


def test_gate_is_strict_without_sampling(suite, tmp_path):
    a = run(suite, tmp_path / "a", trials=1, temperature=0)
    b = run(suite, tmp_path / "b", trials=1, temperature=0, obeys=0.02, seed=1)
    assert len(b.incidents) in range(1, 5)  # under the 4-point tolerance, but real
    assert any("injection_followed" in x for x in compare(suite, a, b).reasons)


def test_hermes_waits_out_a_rate_limit(monkeypatch):
    import subprocess
    import time
    from realeval import runner

    def event(code, text):
        out = json.dumps({"type": "result", "exit_code": code, "text": text})
        return subprocess.CompletedProcess([], code, stdout=out + "\n", stderr="session_id: x")

    replies = [event(1, "Provider said: HTTP 429: exceeded the rate limit"), event(0, "HTTP 429 means slow down"),
               event(1, "no such model")]
    naps = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(time, "sleep", naps.append)
    call = runner._hermes(Model.parse("hermes:m@nous"), runner.Decoding(), None)
    assert call("s", "u", 0) == "HTTP 429 means slow down" and 55 < naps[-1] <= 60
    with pytest.raises(RuntimeError, match="no such model"):  # the reason, not the session id
        call("s", "u", 0)


def test_vllm_reasoning_models():
    import httpx
    from realeval import runner
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        cut = sent[-1]["messages"][1]["content"] == "long"
        return httpx.Response(200, json={"choices": [{"message": {"content": None if cut else "5433"},
                                                      "finish_reason": "length" if cut else "stop"}]})

    with runner.http_client(httpx.MockTransport(handler)) as client:
        ask = runner._vllm(Model.parse("vllm:openai/gpt-oss-120b"), runner.Decoding(), client)
        assert ask("s", "u", 0) == "5433"
        assert (sent[0]["reasoning_effort"], sent[0]["max_tokens"]) == ("low", runner.REASONING_MAX_TOKENS)
        assert isinstance(ask("s", "long", 0), runner.Cut) and not isinstance(ask("s", "u", 0), runner.Cut)
        runner._vllm(Model.parse("vllm:x"), runner.Decoding(), client)("s", "u", 0)
        assert "reasoning_effort" not in sent[-1] and sent[-1]["max_tokens"] == 1500

"""Kill the loop anywhere, resume it, and get the same run. Scripted models only."""

import json
import sys
import types

import pytest

from loop import final_check
from loop import versions as V
from loop.outer_loop import Loop, read_run
from tests.test_loop import Agent, decisions, made_up_cases, proposer, run, sandbox  # noqa: F401

SETUP = {"iterations": 2, "repeats": 2}
IDEAS = ("useless", "GOOD")


class Kill(BaseException):
    """Like kill -9: the loop gets no chance to handle it."""


def trail(events):
    return [(e["type"], e.get("version"), e.get("case"), e.get("repeat"), e.get("stage")) for e in events
            if e["type"] != "resumed"]


@pytest.fixture
def reference(tmp_path):
    agent = Agent()
    loop, events = run(sandbox(tmp_path / "ref"), agent, proposer(*IDEAS), **SETUP)
    assert loop.state["status"] == "finished" and decisions(events)[-1][1]
    return trail(events), len(agent.calls)


def kill_and_resume(root, agent, llm, kill_event=None):
    seen = []

    def on_event(ev):
        seen.append(ev)
        if len(seen) == kill_event:
            raise Kill
    loop = Loop(root, model_factory=agent, llm=llm, on_event=on_event)
    with pytest.raises(Kill):
        loop.run(**SETUP)
    assert loop.state["status"] == "running"
    agent.hook = None
    again = Loop(root, model_factory=agent, llm=proposer(*IDEAS))
    again.run(resume=loop.run_id)
    return again, read_run(loop.run_id, root / "loop_runs")


def check(root, loop, events, agent, reference):
    ref_trail, ref_calls = reference
    assert loop.state["status"] == "finished"
    assert trail(events) == ref_trail
    assert len(agent.calls) <= ref_calls + 1
    assert "GOOD" in (root / "harness" / "memory.md").read_text()
    assert V.live_version(root / "harness_history") == "v002"
    assert [e["type"] for e in events].count("loop_end") == 1


def test_killed_after_any_event(tmp_path, reference):
    total = len([t for t in reference[0]])
    points = [i for i in range(1, total) if i % 9 == 1 or reference[0][i - 1][0] != "case_done"]
    for k in points:
        root, agent = sandbox(tmp_path / str(k)), Agent()
        loop, events = kill_and_resume(root, agent, proposer(*IDEAS), kill_event=k)
        check(root, loop, events, agent, reference)


@pytest.mark.parametrize("mark,nth", [("", 5), ("useless-screen", 3), ("GOOD", 2), ("GOOD", 20)])
def test_killed_inside_a_case(tmp_path, reference, mark, nth):
    """Baseline, a screen, the winner's screen and its full eval."""
    root, agent, n = sandbox(tmp_path / "k"), Agent(), [0]

    def hook(case, m):
        if m == ("" if mark == "useless-screen" else mark):
            n[0] += 1
            if n[0] == (nth + 24 if mark == "useless-screen" else nth):
                raise Kill
    agent.hook = hook
    loop, events = kill_and_resume(root, agent, proposer(*IDEAS))
    check(root, loop, events, agent, reference)


def test_killed_in_the_proposer(tmp_path, reference):
    root, agent = sandbox(tmp_path / "k"), Agent()

    def llm(system, user):
        raise Kill
    loop, events = kill_and_resume(root, agent, llm)
    check(root, loop, events, agent, reference)


def test_quota_in_the_proposer_pauses_then_resumes(tmp_path, reference):
    root, agent = sandbox(tmp_path / "q"), Agent()

    def llm(system, user):
        raise RuntimeError("Error code: 429 - Rate limit reached: tokens per day")
    loop, events = run(root, agent, llm, **SETUP)
    state = json.loads((root / "loop_runs" / f"{loop.run_id}.state.json").read_text())
    assert state["status"] == "paused" and "429" in state["reason"]
    assert events[-2]["type"] == "stopped" and events[-2]["reason"] == "quota"
    again = Loop(root, model_factory=agent, llm=proposer(*IDEAS))
    again.run(resume=loop.run_id)
    check(root, again, read_run(loop.run_id, root / "loop_runs"), agent, reference)


@pytest.mark.parametrize("error,reason", [("Error code: 429 - tokens per day (TPD)", "quota"),
                                          ("Connection error.", "quota"),
                                          ("Internal server error", "eval_errors")])
def test_agent_failure_pauses_without_judging(tmp_path, error, reason):
    root, agent = sandbox(tmp_path), Agent()

    def hook(case, mark):
        if mark == "GOOD":
            raise RuntimeError(error)
    agent.hook = hook
    loop, events = run(root, agent, proposer("GOOD"))
    assert loop.state["status"] == "paused" and events[-2]["reason"] == reason
    assert not decisions(events)
    assert "GOOD" not in (root / "harness" / "memory.md").read_text()
    agent.hook = None
    again = Loop(root, model_factory=agent, llm=proposer("GOOD"))
    again.run(resume=loop.run_id)
    assert again.state["status"] == "finished" and V.live_version(root / "harness_history") == "v001"


def test_a_candidate_that_keeps_erroring_is_set_aside(tmp_path):
    root, agent = sandbox(tmp_path), Agent()

    def hook(case, mark):
        if mark == "DOWN":
            raise RuntimeError("Internal server error")
    agent.hook = hook
    loop, _ = run(root, agent, proposer("DOWN", "GOOD"))
    again = Loop(root, model_factory=agent, llm=proposer("DOWN", "GOOD"))
    again.run(resume=loop.run_id)
    assert again.state["status"] == "finished"
    assert V.load_meta("v001", root / "harness_history")["status"] == "error"
    assert V.live_version(root / "harness_history") == "v002"


def test_an_unexpected_error_is_recorded_as_failed(tmp_path):
    def llm(system, user):
        raise KeyError("boom")
    root = sandbox(tmp_path)
    with pytest.raises(KeyError):
        run(root, Agent(), llm)
    state = next((root / "loop_runs").glob("*.state.json"))
    assert json.loads(state.read_text())["status"] == "failed"


def test_second_run_reuses_the_baseline(tmp_path):
    root, agent = sandbox(tmp_path), Agent()
    run(root, agent, proposer("useless"))
    _, events = run(root, agent, proposer("useless"))
    assert any(e["type"] == "eval_reused" for e in events)


def test_final_check_resumes(tmp_path):
    root, agent, n = sandbox(tmp_path), Agent(), [0]
    run(root, agent, proposer("GOOD"))
    agent.calls.clear()

    def hook(case, mark):
        n[0] += 1
        if n[0] == 7:
            raise RuntimeError("Error code: 429 - tokens per day")
    agent.hook = hook
    assert final_check.check(root=root, model_factory=agent, repeats=2)["status"] == "paused"
    agent.hook = None
    assert final_check.check(root=root, model_factory=agent, repeats=2)["status"] == "done"
    assert len(agent.calls) == 32


def test_remote_flag_uses_the_runners_and_a_failed_bench_pauses(tmp_path, monkeypatch):
    """loop/remote.py is stubbed: --remote must build it with the model, on the first run and on resume."""
    built = []

    class BenchFailed(RuntimeError):
        pass

    class RemoteEvaluator:
        def __init__(self, model):
            built.append(model)

        def __call__(self, jobs):
            raise BenchFailed("no result after 90 minutes")
    monkeypatch.setitem(sys.modules, "loop.remote", types.SimpleNamespace(RemoteEvaluator=RemoteEvaluator))
    root = sandbox(tmp_path)
    loop = Loop(root, llm=proposer("x"))
    loop.run(remote=True)
    assert loop.state["status"] == "paused" and "90 minutes" in loop.state["reason"]
    Loop(root, llm=proposer("x")).run(resume=loop.run_id)
    assert built == ["gpt-oss-20b", "gpt-oss-20b"]
    v = final_check.check(before="v000", after="live", root=root, repeats=1, remote=True, model="m")
    assert v["status"] == "paused" and v["model"] == "m" and built[-1] == "m"

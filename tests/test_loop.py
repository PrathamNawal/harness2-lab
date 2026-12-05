"""Offline tests for the Harness² outer loop: scripted agent model, scripted proposer, temp folder."""

import json
import shutil
from pathlib import Path

import pytest

from agent.agent import build_model
from loop import proposer as P
from loop import versions as V
from loop.outer_loop import Loop, read_run
from tests.test_offline import _completion

ROOT = Path(__file__).resolve().parent.parent


def _agent_factory(harness):
    """A real Agno Groq model whose client fakes the agent: it says 'final sale' and
    offers a return only if the harness memory contains a magic lesson."""
    model = build_model(harness, api_key="test-key")
    client = model.get_client()

    def create(**kw):
        system = kw["messages"][0]["content"]
        if "MAGIC" in system:
            return _completion("That item is final sale. You can start a return once it arrives.")
        return _completion("Sorry, I can't help with that.")
    client.chat.completions.create = create
    return model


def _proposer(edit_text):
    def llm(system, user):
        assert "Failing eval cases" in user and "FAILED CHECK" in user
        return json.dumps({"diagnosis": "Agent never mentions the policy.", "hypothesis": "A lesson helps.",
                           "change_summary": "Add a lesson", "edits": [
                               {"file": "memory.md", "op": "append", "text": edit_text}]}), {"input_tokens": 1, "output_tokens": 1}
    return llm


@pytest.fixture
def sandbox(tmp_path):
    shutil.copytree(ROOT / "harness", tmp_path / "harness")
    return tmp_path


def test_apply_edits_rules():
    files = V.read_files(ROOT / "harness")
    new = P.apply_edits(files, [{"file": "tools.json", "op": "describe", "tool": "cancel_order", "description": "New."},
                                {"file": "system_prompt.md", "op": "replace", "find": "Style:", "replace": "Tone:"}])
    assert "Tone:" in new["system_prompt.md"]
    assert {t["name"]: t["description"] for t in json.loads(new["tools.json"])}["cancel_order"] == "New."
    with pytest.raises(P.InvalidProposal):
        P.apply_edits(files, [{"file": "config.json", "op": "replace", "find": "a", "replace": "b"}])
    with pytest.raises(P.InvalidProposal):
        P.apply_edits(files, [{"file": "system_prompt.md", "op": "replace", "find": "{store_date}", "replace": "x"}])
    with pytest.raises(P.InvalidProposal):
        P.apply_edits(files, [{"file": "system_prompt.md", "op": "replace", "find": "not in the prompt", "replace": "x"}])


def test_loop_keeps_an_improvement(sandbox):
    events = []
    loop = Loop(sandbox, model_factory=_agent_factory, llm=_proposer("- MAGIC: mention final sale and returns."),
                on_event=events.append)
    run_id = loop.run(iterations=1, subset="quick")

    metas = {m["id"]: m for m in V.list_versions(sandbox / "harness_history")}
    assert metas["v000"]["status"] == "baseline" and metas["v001"]["status"] == "accepted"
    assert metas["v001"]["score"] > metas["v001"]["parent_score"]
    assert "MAGIC" in (sandbox / "harness" / "memory.md").read_text()        # promoted to live
    assert json.loads((sandbox / "harness" / "config.json").read_text())["name"] == "v001"
    types = [e["type"] for e in events]
    for t in ("loop_start", "eval_done", "proposal", "candidate", "decision", "loop_end"):
        assert t in types
    assert [e["stage"] for e in events if e["type"] == "stage"] == ["diagnose", "propose", "validate", "evaluate", "decide"]
    assert read_run(run_id, sandbox / "loop_runs") == events           # the log replays exactly
    cand = next(e for e in events if e["type"] == "candidate")
    assert cand["diff"][0]["file"] == "memory.md" and cand["diff"][0]["added"] == 1
    assert len(list((sandbox / "evals" / "results").glob("*.json"))) == 2   # baseline + candidate


def test_loop_rejects_no_gain_and_reuses_parent_eval(sandbox):
    events = []
    Loop(sandbox, model_factory=_agent_factory, llm=_proposer("- A useless lesson."), on_event=events.append).run(2, "quick")
    metas = {m["id"]: m for m in V.list_versions(sandbox / "harness_history")}
    assert metas["v001"]["status"] == "rejected" and metas["v002"]["status"] == "rejected"
    assert "useless" not in (sandbox / "harness" / "memory.md").read_text()
    # a second loop run reuses v000's saved quick-set eval instead of spending tokens again
    events.clear()
    Loop(sandbox, model_factory=_agent_factory, llm=_proposer("- x"), on_event=events.append).run(1, "quick")
    assert "eval_reused" in [e["type"] for e in events]


def test_invalid_proposal_is_logged_not_fatal(sandbox):
    def bad(system, user):
        return json.dumps({"diagnosis": "d", "change_summary": "c", "edits": [
            {"file": "config.json", "op": "replace", "find": "a", "replace": "b"}]}), {}
    events = []
    Loop(sandbox, model_factory=_agent_factory, llm=bad, on_event=events.append).run(1, "quick")
    assert any(e["type"] == "proposal_invalid" for e in events)
    assert V.load_meta("v001", sandbox / "harness_history")["status"] == "invalid"


def test_loop_reruns_a_baseline_that_hit_errors(sandbox):
    """A saved parent eval with zero tokens or errors (a rate-limited run) is never reused as the baseline."""
    Loop(sandbox, model_factory=_agent_factory, llm=_proposer("- A useless lesson."), on_event=lambda e: None).run(1, "quick")
    meta = V.load_meta("v000", sandbox / "harness_history")
    saved = Path(meta["scores"]["quick"]["result_path"])
    bogus = json.loads(saved.read_text())
    bogus["summary"].update(errors=2)
    saved.write_text(json.dumps(bogus))
    events = []
    Loop(sandbox, model_factory=_agent_factory, llm=_proposer("- x"), on_event=events.append).run(1, "quick")
    types = [e["type"] for e in events]
    assert "eval_reused" not in types
    assert any(e["type"] == "eval_done" and e["kind"] == "loop-baseline" for e in events)


def test_loop_stops_when_candidate_eval_errors(sandbox):
    def flaky_factory(harness):
        if "MAGIC" in harness.memory:   # the candidate's evals fail
            model = build_model(harness, api_key="test-key")

            def create(**kw):
                raise RuntimeError("Internal server error")
            model.get_client().chat.completions.create = create
            return model
        return _agent_factory(harness)
    events = []
    Loop(sandbox, model_factory=flaky_factory, llm=_proposer("- MAGIC lesson"), on_event=events.append).run(2, "quick")
    assert V.load_meta("v001", sandbox / "harness_history")["status"] == "error"
    assert "MAGIC" not in (sandbox / "harness" / "memory.md").read_text()
    assert any(e["type"] == "stopped" and e["reason"] == "eval_errors" for e in events)
    assert not V.list_versions(sandbox / "harness_history")[-1]["id"] == "v002"

"""Offline tests for the Harness² outer loop: scripted agent model, scripted proposer, temp folder.

The cases are made up (the agent "passes" one by replying OK), so each test controls
exactly which cases a candidate fixes or breaks.
"""

import json
import re
import shutil
from pathlib import Path

import pytest

from agent.agent import build_model
from evals import run_evals as R
from loop import final_check
from loop import proposer as P
from loop import versions as V
from loop.outer_loop import Loop, read_run
from tests.test_offline import _completion

ROOT = Path(__file__).resolve().parent.parent
TRAIN = [f"t{i:02d}" for i in range(12)]
HELD = [f"h{i:02d}" for i in range(8)]
BROKEN_AT_START = 6   # t00..t05 (and h00..h05) fail on the starting harness


class Agent:
    """A real Agno Groq model with a fake client. What passes depends on the harness text."""

    def __init__(self):
        self.calls = []   # (case, harness marker)
        self.seen = set()
        self.hook = None

    def __call__(self, harness):
        model = build_model(harness, api_key="test-key")

        def create(**kw):
            system = kw["messages"][0]["content"]
            case = [m["content"] for m in kw["messages"] if m["role"] == "user"][-1]
            mark = next((m for m in ("GOOD", "BREAK", "LUCKY", "DOWN") if m in system), "")
            if self.hook:
                self.hook(case, mark)
            self.calls.append((case, mark))
            ok = int(case[1:]) >= BROKEN_AT_START
            if mark == "GOOD":
                ok = True
            elif mark == "BREAK":
                ok = case != "t11"
            elif mark == "LUCKY" and case == "t00" and case not in self.seen:   # right once, by chance
                self.seen.add(case)
                ok = True
            return _completion("OK" if ok else "No.")
        model.get_client().chat.completions.create = create
        return model


def proposer(*ideas, log=None):
    """Each idea becomes one candidate that appends it to memory."""
    def llm(system, user):
        if log is not None:
            log.append(user)
        return json.dumps({"diagnosis": "d", "candidates": [
            {"hypothesis": "h", "change_summary": idea, "edits": [
                {"file": "memory.md", "op": "append", "text": f"- {idea}"}]} for idea in ideas]}), \
            {"input_tokens": 1, "output_tokens": 1}
    return llm


@pytest.fixture(autouse=True)
def made_up_cases(tmp_path, monkeypatch):
    cases = [{"id": c, "description": c, "turns": [c], "checks": {"reply_must_match": ["OK"]}} for c in TRAIN + HELD]
    (tmp_path / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    (tmp_path / "subsets.json").write_text(json.dumps({"train": TRAIN, "heldout": HELD, "mixed": ["t00", "h00"]}))
    monkeypatch.setattr(R, "CASES", tmp_path / "cases.jsonl")
    monkeypatch.setattr(R, "SUBSETS", tmp_path / "subsets.json")


def sandbox(path: Path) -> Path:
    shutil.copytree(ROOT / "harness", path / "harness")
    return path


def run(root, agent, llm, **kw):
    events = []
    loop = Loop(root, model_factory=agent, llm=llm, on_event=events.append)
    loop.run(**{"iterations": 1, "repeats": 2, **kw})
    return loop, events


def decisions(events):
    return [(e["version"], e["accepted"], e["screened_out"]) for e in events if e["type"] == "decision"]


def test_scores_candidates_as_one_batch_of_jobs(tmp_path):
    """The loop only asks evaluate(jobs): here a fake runner answers, with no agent at all."""
    batches = []

    def evaluate(jobs):
        batches.append([(Path(d).name, len(ids), n) for d, ids, n in jobs])
        return [{"results": [{"id": c, "repeat": r, "all_passed": int(c[1:]) >= 6 or "GOOD" in (Path(d) / "memory.md").read_text(),
                              "score": 1, "error": None, "checks": [], "trace": [], "actions": [], "description": c,
                              "usage": {"input_tokens": 1, "output_tokens": 1}} for r in range(n) for c in ids]}
                for d, ids, n in jobs]
    events = []
    Loop(sandbox(tmp_path), llm=proposer("a", "GOOD", "b"), evaluate=evaluate, on_event=events.append).run(1, repeats=2)
    assert batches == [[("v000", 12, 2)], [("v001", 9, 1), ("v002", 9, 1), ("v003", 9, 1)], [("v002", 12, 2)]]
    assert [d[:2] for d in decisions(events)] == [("v001", False), ("v002", True), ("v003", False)]
    v = final_check.check(root=tmp_path, evaluate=evaluate, repeats=1)
    assert (v["before"], v["after"], v["verdict"]) == ("v000", "v002", "better")
    assert [n for n, _, _ in batches[-1]] == ["v000", "harness"]


def test_keeps_a_better_candidate(tmp_path):
    root, agent = sandbox(tmp_path), Agent()
    loop, events = run(root, agent, proposer("GOOD"))
    assert loop.state["status"] == "finished"
    assert decisions(events) == [("v001", True, False)]
    d = next(e for e in events if e["type"] == "decision")
    assert d["low"] > 0 and d["parent_score"] == 0.5 and d["score"] == 1.0 and len(d["fixed"]) == 6
    assert "GOOD" in (root / "harness" / "memory.md").read_text()
    assert V.load_meta("v001", root / "harness_history")["status"] == "accepted"
    assert read_run(loop.run_id, root / "loop_runs") == events
    assert events[-1]["type"] == "loop_end" and events[-1]["status"] == "finished"
    assert len(list((root / "evals" / "results").glob("*.json"))) == 2   # baseline + candidate


def test_rejects_a_lucky_candidate_and_a_breaking_one(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "BROKEN_AT_START", 8)   # so fixing all but breaking one is clearly a net gain
    root, agent, prompts = sandbox(tmp_path), Agent(), []
    _, events = run(root, agent, proposer("LUCKY", "BREAK", "useless", log=prompts), iterations=2)
    assert decisions(events)[:3] == [("v001", False, False), ("v002", False, False), ("v003", False, True)]
    lucky, breaking = [e for e in events if e["type"] == "decision"][:2]
    assert next(e for e in events if e["type"] == "screen")["promising"]   # the screen was fooled, the full set was not
    assert lucky["diff"] <= 0 or lucky["low"] <= 0
    assert breaking["low"] > 0 and "t11" in breaking["text"] and breaking["broken"] == ["t11"]
    assert (root / "harness" / "memory.md").read_text() == (ROOT / "harness" / "memory.md").read_text()
    assert "It broke: t11" in prompts[1]                       # the proposer hears what it broke
    assert "reply_must_match" in prompts[0] and "8 case(s)" in prompts[0]   # grouped failures


def test_one_lucky_case_is_not_enough(tmp_path):
    """A candidate that really fixes one case of twelve: the interval still touches zero."""
    class OneFix(Agent):
        def __call__(self, harness):
            model = super().__call__(harness)
            inner = model.get_client().chat.completions.create
            if "ONE" in harness.memory:
                model.get_client().chat.completions.create = lambda **kw: (
                    _completion("OK") if kw["messages"][-1]["content"] == "t00" else inner(**kw))
            return model
    _, events = run(sandbox(tmp_path), OneFix(), proposer("ONE"))
    d = next(e for e in events if e["type"] == "decision")
    assert not d["accepted"] and d["diff"] > 0 and d["low"] <= 0


def test_refuses_heldout(tmp_path):
    for subset in ("heldout", "holdout", "all", "mixed"):
        with pytest.raises(ValueError):
            run(sandbox(tmp_path / subset), Agent(), proposer("x"), subset=subset)
        assert not list((tmp_path / subset / "loop_runs").glob("*"))


def test_invalid_and_specific_edits_are_refused(tmp_path):
    root = sandbox(tmp_path)
    _, events = run(root, Agent(), proposer("Always refund ORD-10001", "GOOD"))
    assert [e["type"] for e in events if e["type"] in ("proposal_invalid", "decision")] == ["proposal_invalid", "decision"]
    assert V.load_meta("v001", root / "harness_history")["status"] == "invalid"
    assert V.load_meta("v002", root / "harness_history")["status"] == "accepted"


def test_apply_edits_rules():
    files = V.read_files(ROOT / "harness")
    new = P.apply_edits(files, [{"file": "tools.json", "op": "describe", "tool": "cancel_order", "description": "New."},
                                {"file": "system_prompt.md", "op": "replace", "find": "Style:", "replace": "Tone:"},
                                {"file": "memory.md", "op": "append", "text": "- Check the return window first."}])
    assert "Tone:" in new["system_prompt.md"]
    for text in ("Maya is Gold.", "Mail lena.okafor@example.com.", "Webcams have a warranty.", "See ORD-99999.",
                 "The Lumen 4K Webcam is special.", "Customer C-003 may not."):
        with pytest.raises(P.InvalidProposal):
            P.apply_edits(files, [{"file": "memory.md", "op": "append", "text": text}])
    for edit in ({"file": "config.json", "op": "replace", "find": "a", "replace": "b"},
                 {"file": "system_prompt.md", "op": "replace", "find": "{store_date}", "replace": "x"},
                 {"file": "system_prompt.md", "op": "replace", "find": "not in the prompt", "replace": "x"}):
        with pytest.raises(P.InvalidProposal):
            P.apply_edits(files, [edit])


@pytest.mark.parametrize("text", [
    '```json\n{"diagnosis": "d", "candidates": [{"change_summary": "c", "edits": [1]}]}\n```',
    '<think>{hm}</think> Sure! {"candidates": [{"edits": [1,],},]} hope that helps',
    '{"candidates": [{"change_summary": "two\nlines", "edits": [1]}]',          # cut off
    '{"change_summary": "single old shape", "edits": [1]}',
])
def test_reads_slightly_broken_json(text):
    assert P.propose({"tools.json": "[]", "system_prompt.md": ""}, {"results": []}, [],
                     llm=lambda s, u: (text, {}))["candidates"][0]["edits"] == [1]


def test_bad_json_twice_uses_the_round_and_finishes(tmp_path):
    loop, events = run(sandbox(tmp_path), Agent(), lambda s, u: ("no idea", {}))
    assert loop.state["status"] == "finished" and any(e["type"] == "proposal_invalid" for e in events)


def test_final_check_runs_once_and_interleaved(tmp_path):
    root, agent = sandbox(tmp_path), Agent()
    run(root, agent, proposer("GOOD"))
    agent.calls.clear()
    v = final_check.check(root=root, model_factory=agent, repeats=2)
    assert v["status"] == "done" and v["verdict"] == "better" and v["before_rate"] == 0.25 and v["after_rate"] == 1.0
    assert v["low"] > 0 and "per_case" not in v
    assert len(agent.calls) == 2 * 2 * len(HELD)
    assert [m for _, m in agent.calls[:4]] == ["", "GOOD", "GOOD", ""]   # alternating, not one side then the other
    assert (v["before"], v["after"]) == ("v000", "v001")
    agent.calls.clear()
    assert final_check.check(root=root, model_factory=agent, repeats=2) == v and not agent.calls

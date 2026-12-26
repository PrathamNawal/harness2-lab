"""Every page of the app, run headless with Streamlit's AppTest on small made-up files. No key, no network."""

import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "app")]

import common  # noqa: E402
import story  # noqa: E402
from loop import versions as V  # noqa: E402

PAGES = ["views/home.py", "views/chat.py", "views/architecture.py", "views/evals.py", "views/self_improve.py"]
MODEL = "made-up-model"
RULE = "Read the refunds policy before starting any return."


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """An empty lab (no runs, versions or results) that a test fills; the pages read it instead of the repo's."""
    import streamlit as st
    st.cache_data.clear()
    for name in ("GITHUB_TOKEN", "GITHUB_REPO", "LAB_PASSCODE"):
        monkeypatch.delenv(name, raising=False)
    runs, history, results = tmp_path / "loop_runs", tmp_path / "harness_history", tmp_path / "results"
    runs.mkdir()
    results.mkdir()
    monkeypatch.setattr(story, "RUNS", runs)
    monkeypatch.setattr(V, "HISTORY", history)
    monkeypatch.setattr(common, "RESULTS", results)
    return tmp_path


def page(name) -> AppTest:
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    at.switch_page(name).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def text(at) -> str:
    parts = [x.value for kind in (at.markdown, at.caption, at.success, at.warning, at.info, at.error, at.code) for x in kind]
    parts += [f"{m.label} {m.value} {m.delta}" for m in at.metric] + [e.label for e in at.expander]
    return "\n".join(parts)


def version(lab, vid, status, prompt, **meta):
    folder = lab / "harness_history" / vid
    V.write_files(folder, {**V.read_files(ROOT / "harness"), "system_prompt.md": prompt})
    V.save_meta({"id": vid, "status": status, "scores": {}, **meta}, lab / "harness_history")


def write_run(lab, events, run_id="20260101-000000", state=None):
    lines = [json.dumps({"t": "2026-01-01T00:00:00", "run_id": run_id, **e}) for e in events]
    (lab / "loop_runs" / f"{run_id}.jsonl").write_text("\n".join(lines) + "\n")
    if state:
        (lab / "loop_runs" / f"{run_id}.state.json").write_text(json.dumps({"run_id": run_id, **state}))


def start():
    return {"type": "loop_start", "iterations": 2, "subset": "quick", "parent": "v000", "cases": ["a", "b"],
            "model": MODEL, "proposer_model": MODEL}


def idea(i, vid, accepted, change, score):
    return [{"type": "proposal", "iteration": i, "diagnosis": "Kit read the wrong policy.", "hypothesis": "",
             "change_summary": change, "edits": []},
            {"type": "decision", "iteration": i, "version": vid, "parent": "v000", "accepted": accepted,
             "text": "Passed more cases." if accepted else "No better than before.", "parent_score": 0.5, "score": score,
             "low": -0.1, "high": 0.4, "fixed": ["a"] if accepted else [], "broken": [], "parent_tokens": 10, "tokens": 9}]


def final(lab, after, rate, low, high, verdict, status="done", model=MODEL):
    f = {"id": "x", "status": status, "reason": "quota used up", "created_at": "2026-01-02", "before": "v000",
         "after": after, "subset": "holdout", "repeats": 3, "cases": 5, "model": model}
    if status == "done":
        f |= {"before_rate": 0.4, "after_rate": rate, "diff": rate - 0.4, "low": low, "high": high, "verdict": verdict}
    (lab / "loop_runs" / "final_check-x.json").write_text(json.dumps(f))


def improved_run(lab):
    version(lab, "v000", "baseline", "You are Kit.\n")
    version(lab, "v001", "rejected", "You are Kit. Be brief.\n", parent="v000")
    version(lab, "v002", "accepted", f"You are Kit.\n{RULE}\n", parent="v000")
    write_run(lab, [start(), *idea(1, "v001", False, "Be shorter", 0.5), *idea(2, "v002", True, "Name the policy", 1.0),
                    {"type": "loop_end", "live": "v002", "status": "finished"}], state={"status": "finished", "reason": ""})


@pytest.mark.parametrize("name", PAGES)
def test_every_page_renders_with_nothing_saved(lab, name):
    page(name)


def test_story_of_a_run_that_improved(lab):
    improved_run(lab)
    final(lab, "v002", 0.8, 0.1, 0.6, "better")
    shown = text(page("views/self_improve.py"))
    assert "**Yes.**" in shown and "Before · playbook v000 40%" in shown and "After · playbook v002 80% +40 points" in shown
    assert "from **+10 to +60 points**" in shown and "real improvement" in shown
    assert "❌ Rejected** — Be shorter" in shown and "✅ Kept** — Name the policy" in shown
    assert f"+{RULE}" in shown and "No improvement found" not in shown


def test_no_clear_difference_is_said_plainly(lab):
    improved_run(lab)
    final(lab, "v002", 0.5, -0.1, 0.3, "no clear difference")
    shown = text(page("views/self_improve.py"))
    assert "No clear improvement found" in shown and "could easily be chance" in shown and "**Yes.**" not in shown


def test_nothing_kept_is_no_improvement(lab):
    version(lab, "v000", "baseline", "You are Kit.\n")
    write_run(lab, [start(), *idea(1, "v001", False, "Be shorter", 0.5),
                    {"type": "proposal_invalid", "iteration": 2, "round": 1, "text": "The text to replace is missing."},
                    {"type": "loop_end", "live": "v000", "status": "finished"}])
    shown = text(page("views/self_improve.py"))
    assert "No improvement found" in shown and "tried 2 idea(s) and kept none" in shown
    assert "Not usable" in shown and "**Nothing.** No edit was kept." in shown


def test_paused_run_says_how_to_continue(lab):
    version(lab, "v000", "baseline", "You are Kit.\n")
    write_run(lab, [start(), {"type": "stopped", "status": "paused", "reason": "quota", "text": "Quota used up."},
                    {"type": "loop_end", "live": "v000", "status": "paused"}],
              state={"status": "paused", "reason": "Quota used up."})
    shown = text(page("views/self_improve.py"))
    assert "paused, not finished" in shown and "python -m loop.outer_loop --resume 20260101-000000" in shown
    assert "No improvement found" not in shown  # it never got to try


def test_continue_button_resumes_that_run(lab, monkeypatch):
    from loop.outer_loop import Loop
    resumed = []
    monkeypatch.setattr(Loop, "run", lambda self, **kw: resumed.append(kw))
    version(lab, "v000", "baseline", "You are Kit.\n")
    write_run(lab, [start()], state={"status": "paused", "reason": "quota"})
    at = page("views/self_improve.py")
    assert at.button(key="resume-20260101-000000").disabled  # no key yet
    at.text_input(key="groq_key_input").set_value("gsk_made_up").run()
    at.button(key="resume-20260101-000000").click().run()
    assert not at.exception and resumed == [{"resume": "20260101-000000"}]


def test_run_saved_by_the_older_loop(lab):
    """Shapes on the lab-history branch: no state file, no intervals, no final check."""
    old = [start(), {"type": "stage", "iteration": 1, "stage": "evaluate", "text": ""},
           {"type": "case_done", "version": "v001", "iteration": 1, "case": "a", "score": 1.0, "passed": True,
            "error": None, "failed": [], "tools": []},
           {"type": "stopped", "reason": "daily_limit", "text": "Daily quota used up."}, {"type": "loop_end", "live": "v000"}]
    write_run(lab, old)
    shown = text(page("views/self_improve.py"))
    assert "older version of the loop" in shown and "passed 1 of 1" in shown


def result(case, ok, repeat):
    return {"id": case, "description": f"case {case}", "all_passed": ok, "score": float(ok), "repeat": repeat,
            "checks": [{"check": "called get_order", "passed": ok}], "trace": [], "actions": [], "error": None}


def saved_run(lab, name, model, outcomes, harness="v000"):
    results = [result(c, ok, k) for c, oks in outcomes.items() for k, ok in enumerate(oks)]
    summary = {"harness": harness, "subset": "quick", "kind": "manual", "model": model, "errors": 0,
               "started_at": f"2026-01-0{name}T00:00:00", "cases": len(outcomes), "input_tokens": 1, "output_tokens": 1,
               "cases_passed": sum(all(o) for o in outcomes.values()), "mean_score": 0.5}
    (lab / "results" / f"2026010{name}_{harness}_quick.json").write_text(json.dumps({"summary": summary, "results": results}))


def test_report_card_counts_repeats(lab):
    saved_run(lab, 1, MODEL, {"a": [True, True, True], "b": [False, False, True]})
    at = page("views/evals.py")
    shown = text(at)
    assert "quick set · playbook v000 67% passed 2 cases × 3 repeats" in shown
    assert "failed 2 of 3 tries" in shown and "different models" not in shown


def test_report_card_keeps_models_apart(lab):
    saved_run(lab, 1, "model-one", {"a": [True], "b": [True]})
    saved_run(lab, 2, "model-two", {"a": [False], "b": [False]}, harness="v001")
    at = page("views/evals.py")
    shown = text(at)
    assert "**different models**" in shown and "Charts show only runs of `model-two`" in shown
    assert "**Different models** (`model-one` vs `model-two`)" in shown
    runs_shown = [m for m in at.metric if m.label == "Runs on this set"]
    assert runs_shown[0].value == "1"


def test_a_run_with_no_edits_claims_nothing(lab):
    version(lab, "v000", "baseline", "You are Kit.\n")
    write_run(lab, [start(), {"type": "converged", "version": "v000", "text": "Every case passes."},
                    {"type": "loop_end", "live": "v000"}])
    shown = text(page("views/self_improve.py"))
    assert "tried no edits" in shown and "Every case passes." in shown and "No improvement found" not in shown

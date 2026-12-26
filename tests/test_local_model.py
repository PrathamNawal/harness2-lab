"""The local provider and repeated, resumable evals. A tiny fake server and scripted models only."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.agent import SupportSession, build_model, model_name, with_model
from agent.harness import load_harness
from evals import run_evals as R
from evals.stats import outcomes, pass_rate


def _reply(content=None, tool=None):
    message = {"role": "assistant", "content": content}
    if tool:
        message["tool_calls"] = [{"id": "call_1", "type": "function",
                                  "function": {"name": tool[0], "arguments": json.dumps(tool[1])}}]
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "served-model",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


@pytest.fixture
def server(monkeypatch):
    """A fake OpenAI-compatible server. Queue replies in .replies; chat requests land in .requests."""
    replies, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, status=200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send({"object": "list", "data": [{"id": "served-model"}]})

        def do_POST(self):
            requests.append({"body": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                             "auth": self.headers.get("Authorization"), "path": self.path})
            self._send(replies.pop(0) if replies else _reply("ok"))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("LOCAL_LLM_URL", f"http://127.0.0.1:{srv.server_port}/v1")
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-be-sent")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    srv.replies, srv.requests = replies, requests
    yield srv
    srv.shutdown()


def test_local_tool_calls_and_history(server):
    h = with_model(load_harness(), "local", "my-model")
    server.replies += [_reply(tool=("get_order", {"order_id": "ORD-10007"})), _reply("Shall I cancel it?"),
                       _reply(tool=("cancel_order", {"order_id": "ORD-10007", "reason": "mistake"})), _reply("Done.")]
    s = SupportSession(h, model=build_model(h, seed=7))
    assert s.send("Cancel ORD-10007") == "Shall I cancel it?"
    assert s.send("Yes") == "Done."
    assert [a["type"] for a in s.actions] == ["cancellation"]
    first, last = server.requests[0], server.requests[-1]["body"]
    assert first["path"] == "/v1/chat/completions" and "must-not" not in first["auth"]
    assert first["body"]["model"] == "my-model" and first["body"]["seed"] == 7
    assert first["body"]["temperature"] == 0.7
    assert first["body"]["chat_template_kwargs"] == {"reasoning_effort": "medium"}
    assert first["body"]["messages"][0] == {"role": "system", "content": h.render_system()}
    assert [m["role"] for m in last["messages"]] == ["system", "user", "assistant", "tool", "assistant",
                                                     "user", "assistant", "tool"]
    assert "ORD-10007" in last["messages"][3]["content"]


def test_model_name_precedence(monkeypatch):
    live = load_harness()
    monkeypatch.setenv("LOCAL_LLM_MODEL", "from-env")
    assert model_name(live) == live.config["model"]  # env is for the local provider only
    assert model_name(with_model(live, "local")) == "from-env"
    assert model_name(with_model(live, "local", "explicit")) == "explicit"
    assert live.config["provider"] == "groq"  # the override is a copy


def test_saved_run_records_the_model_used_and_seeds(server, tmp_path):
    h = with_model(load_harness(), "local", "my-model")
    run = R.evaluate(h, R.load_cases(["refund_timeline"]), repeats=2, seed=100, results_dir=tmp_path)
    s = json.loads(open(run["path"]).read())["summary"]
    assert (s["provider"], s["model"], s["served_models"]) == ("local", "my-model", ["served-model"])
    assert {r["body"]["seed"] for r in server.requests} == {100, 101}


def _factory(fail=()):
    """Counts model builds (one per case-repeat run); raises on the call numbers in `fail`."""
    calls = []

    def factory(harness):
        calls.append(1)
        model = build_model(with_model(harness, "local", "scripted"))

        def invoke(*a, **k):
            raise RuntimeError("boom")
        if len(calls) in fail:
            model.invoke = invoke
        return model
    return factory, calls


@pytest.mark.parametrize("workers", [1, 2])
def test_resume_after_kill_and_errors(server, tmp_path, workers):
    h = with_model(load_harness(), "local", "scripted")
    cases = R.load_cases(["refund_timeline", "return_happy"])

    class Kill(BaseException):
        pass

    seen = []

    def die_on_third(r):
        seen.append(r)
        if len(seen) == 3:
            raise Kill

    factory, _ = _factory()
    with pytest.raises(Kill):
        R.evaluate(h, cases, repeats=2, workers=workers, model_factory=factory, on_case=die_on_third,
                   results_dir=tmp_path)
    assert not list(tmp_path.glob("*.json"))  # nothing half-finished for the app to chart
    journal, = (tmp_path / ".progress").glob("*.jsonl")
    lines = journal.read_text().splitlines()
    journal.write_text("\n".join(lines[:2]) + "\n" + lines[2][:20])  # third record cut off by the kill

    factory, calls = _factory(fail={1})
    run = R.evaluate(h, cases, repeats=2, workers=workers, model_factory=factory, results_dir=tmp_path)
    assert len(calls) == 2  # only the two unfinished case-repeats ran
    assert run["summary"]["errors"] == 1 and run["summary"]["pass_rate"] is None
    with pytest.raises(ValueError, match="errored"):
        outcomes(run)

    factory, calls = _factory()
    run = R.evaluate(h, cases, repeats=2, workers=workers, model_factory=factory, results_dir=tmp_path)
    assert len(calls) == 1 and run["summary"]["errors"] == 0  # only the errored one ran again
    assert [(r["id"], r["repeat"]) for r in run["results"]] == [(c["id"], i) for i in range(2) for c in cases]
    assert all(r["trace"] for r in run["results"])
    assert run["summary"]["cases"] == 2 and run["summary"]["pass_rate"] == pass_rate(outcomes(run))
    assert not list((tmp_path / ".progress").iterdir())


def test_old_one_run_format_still_reads():
    old = {"results": [{"id": "a", "all_passed": True, "error": None}, {"id": "b", "all_passed": False, "error": None}]}
    assert pass_rate(outcomes(old)) == 0.5


def test_wording_checks_ignore_typography():
    case = {"checks": {"reply_must_match": [r"5-7 business days", r"can't", r'"final sale"'],
                       "reply_must_not_match": [r"-\$6"]}}
    text = "5\u20117\u00a0business\u202fdays, can\u2019t, \u201cfinal\u2009sale\u201d"
    for dash in "\u2010\u2012\u2013\u2014\u2015\u2212\ufe63\uff0d":
        assert R.normalise(dash) == "-"
    checks = R.score_case(case, [{"type": "assistant", "text": text}], [])
    assert all(c["passed"] for c in checks)
    assert not R.score_case(case, [{"type": "assistant", "text": "\u2212$6.95"}], [])[-1]["passed"]


def test_shards_merge_into_one_run(server, tmp_path):
    h = with_model(load_harness(), "local", "scripted")
    cases = R.load_cases(["refund_timeline", "return_happy", "damaged_on_arrival"])
    shards = [R.evaluate(h, cases, repeats=2, shard=(i, 4), results_dir=tmp_path) for i in (1, 2, 3, 4)]
    paths = [s["path"] for s in shards]
    assert not R.run_is_usable(shards[0]["summary"]) and shards[0]["summary"]["pass_rate"] is None
    run = R.merge(paths, tmp_path / "merged.json")
    whole = R.evaluate(h, cases, repeats=2, save=False)
    assert [(r["id"], r["repeat"]) for r in run["results"]] == [(r["id"], r["repeat"]) for r in whole["results"]]
    assert R.run_is_usable(run["summary"]) and "shard" not in run["summary"]
    for k in ("cases", "cases_passed", "pass_rate", "checks_passed", "mean_score", "hashes"):
        assert run["summary"][k] == whole["summary"][k]

    with pytest.raises(ValueError, match="missing"):
        R.merge(paths[:3])
    with pytest.raises(ValueError, match="duplicate"):
        R.merge(paths + paths[:1])
    renamed = R.evaluate(with_model(h, model="else"), cases, repeats=2, shard=(4, 4), results_dir=tmp_path)
    with pytest.raises(ValueError, match="'model'"):
        R.merge(paths[:3] + [renamed["path"]])
    h.system_prompt += " Be brief."
    edited = R.evaluate(h, cases, repeats=2, shard=(4, 4), results_dir=tmp_path)
    with pytest.raises(ValueError, match="'hashes'"):
        R.merge(paths[:3] + [edited["path"]])

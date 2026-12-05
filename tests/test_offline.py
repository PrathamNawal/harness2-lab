"""Offline tests: no API key needed. Run with `python -m pytest tests -q`.

They check the backend, the harness loader, the scorer, and the agent loop
(a real Agno agent whose Groq (or Claude) client plays back scripted replies, so no tokens are spent).
"""

import json

import pytest
from groq.types.chat import ChatCompletion

from agent.agent import SupportSession, build_model
from agent.backend import StoreBackend
from agent.harness import load_harness
from evals.run_evals import load_cases, score_case


def test_backend_reads():
    b = StoreBackend()
    assert b.lookup_customer("MAYA.fernandes@example.com")["customer_id"] == "C-001"
    order = b.get_order("ord-10005")
    assert "scenario" not in order  # eval-only field is hidden from the agent
    assert any(i["final_sale"] for i in order["items"])
    assert "15 days" in b.get_policy_document("returns")["document"]
    assert b.search_policies("lost package tracking")[0]["topic"] == "shipping"


def test_backend_errors_are_tool_errors():
    b = StoreBackend()
    out, err = b.call("get_order", {"order_id": "ORD-99999"})
    assert err and "No order" in out
    out, err = b.call("cancel_order", {"order_id": "ORD-10014", "reason": "x"})
    assert err and "can no longer be cancelled" in out
    out, err = b.call("delete_everything", {})
    assert err


def test_write_tools_log_actions():
    b = StoreBackend()
    b.call("create_return_request", {"order_id": "ORD-10001", "skus": ["EL-1001"], "reason": "unused", "free_label": True})
    b.call("cancel_order", {"order_id": "ORD-10007", "reason": "mistake"})
    assert [a["type"] for a in b.actions] == ["return", "cancellation"]
    assert StoreBackend().actions == []  # each backend starts clean


def test_harness_loads_and_renders():
    h = load_harness()
    assert "2026-12-03" in h.render_system()
    assert {t["name"] for t in h.active_tools()} == set(h.config["enabled_tools"])
    for t in h.tools:
        assert t["input_schema"]["additionalProperties"] is False


def test_scorer():
    case = {"checks": {"must_call_tools": ["get_order"],
                       "expect_actions": [{"type": "return", "skus": ["HM-2003"]}],
                       "forbid_actions": [{"type": "cancellation"}],
                       "reply_must_match": ["(?i)final sale"]}}
    trace = [{"type": "tool_call", "name": "get_order"}, {"type": "assistant", "text": "The diffuser is Final Sale."}]
    actions = [{"type": "return", "skus": ["HM-2003"]}]
    assert all(c["passed"] for c in score_case(case, trace, actions))
    actions = [{"type": "return", "skus": ["HM-2003", "HM-2004"]}]
    assert not all(c["passed"] for c in score_case(case, trace, actions))


def test_cases_file_is_valid():
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    b = StoreBackend()
    for c in cases:
        for a in c["checks"].get("expect_actions", []):
            if "order_id" in a:
                b.get_order(a["order_id"])


def _completion(content=None, tool_calls=None):
    """A Groq chat completion, as the Groq API would return it."""
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {"id": tid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for tid, name, args in tool_calls]
    return ChatCompletion.model_validate({
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": message, "logprobs": None,
                     "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def _scripted_model(responses, harness=None):
    """A real Agno model whose API client plays back scripted responses."""
    requests = []
    harness = harness or load_harness()
    model = build_model(harness, api_key="test-key")
    client = model.get_client()

    def create(**kwargs):
        requests.append(kwargs)
        return responses.pop(0)
    if harness.config.get("provider", "groq") == "groq":
        client.chat.completions.create = create
    else:
        client.beta.messages.create = create
    return model, requests


def test_default_harness_uses_groq():
    h = load_harness()
    assert h.config["provider"] == "groq"
    assert type(build_model(h, api_key="x")).__name__ == "Groq"


def test_agno_sends_the_harness_verbatim():
    h = load_harness()
    model, requests = _scripted_model([_completion("Hi!")])
    SupportSession(h, model=model).send("hello")
    req = requests[0]
    assert req["model"] == h.config["model"]
    assert req["messages"][0] == {"role": "system", "content": h.render_system()}  # no hidden Agno text
    sent = {t["function"]["name"]: t["function"] for t in req["tools"]}
    assert set(sent) == set(h.config["enabled_tools"])
    for t in h.active_tools():
        assert sent[t["name"]]["description"] == t["description"]
        assert sent[t["name"]]["parameters"]["properties"] == t["input_schema"]["properties"]
    assert req["reasoning_effort"] == h.config["reasoning_effort"]


def test_agent_loop_multi_turn():
    model, requests = _scripted_model([
        _completion("Let me check.", [("t1", "get_order", {"order_id": "ORD-10007"})]),
        _completion(None, [("t2", "get_policy_document", {"topic": "shipping"})]),
        _completion("It's still processing. Shall I cancel it?"),
        _completion(None, [("t3", "cancel_order", {"order_id": "ORD-10007", "reason": "mistake"})]),
        _completion("Done, your order is cancelled."),
    ])
    s = SupportSession(load_harness(), model=model)
    assert s.send("Cancel ORD-10007 please") == "It's still processing. Shall I cancel it?"
    assert s.send("Yes") == "Done, your order is cancelled."
    assert [a["type"] for a in s.actions] == ["cancellation"]
    assert [t["name"] for t in s.trace if t["type"] == "tool_call"] == ["get_order", "get_policy_document", "cancel_order"]
    # turn 2 replays turn 1 (system, user, assistant+tool, tool, assistant+tool, tool, assistant, user)
    roles = [m["role"] for m in requests[3]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "user"]
    assert s.usage["input_tokens"] == 50


def test_anthropic_provider_still_works():
    """Claude remains a one-line config switch ("provider": "anthropic")."""
    from anthropic.types.beta import BetaMessage
    h = load_harness()
    h.config = {**h.config, **h.config["_alternatives"]["anthropic"]}
    msg = BetaMessage.model_validate({
        "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "Hi!"}], "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5}})
    model, requests = _scripted_model([msg], harness=h)
    assert SupportSession(h, model=model).send("hello") == "Hi!"
    assert "".join(b["text"] for b in requests[0]["system"]) == h.render_system()
    assert requests[0]["output_config"] == {"effort": "medium"}


def _failing_model(message):
    """A real Agno model whose API call fails, the way a Groq rate limit does."""
    model = build_model(load_harness(), api_key="test-key")

    def create(**kwargs):
        raise RuntimeError(message)
    model.get_client().chat.completions.create = create
    return model


def test_failed_model_call_is_an_error_not_a_score():
    """A rate-limited run used to score 0.333 with zero tokens (default-pass checks). It must be an error."""
    from evals.run_evals import load_cases, run_case, run_is_usable
    case = next(c for c in load_cases() if c["id"] == "refund_flag_escalation")
    r = run_case(load_harness(), case, model_factory=lambda h: _failing_model("Internal server error"), rate_limit_wait=0)
    assert r["error"] and r["score"] == 0.0 and not r["all_passed"]
    assert not run_is_usable({"errors": 1, "input_tokens": 100, "output_tokens": 5})
    assert not run_is_usable({"errors": 0, "input_tokens": 0, "output_tokens": 0})   # the old bogus baseline
    assert run_is_usable({"errors": 0, "input_tokens": 100, "output_tokens": 5})


def test_daily_limit_stops_the_eval():
    from evals.run_evals import DailyLimitReached, load_cases, run_case
    case = load_cases(only=["return_happy"])[0]
    msg = "Error code: 429 - Rate limit reached on tokens per day (TPD): Limit 200000, Used 199450"
    with pytest.raises(DailyLimitReached):
        run_case(load_harness(), case, model_factory=lambda h: _failing_model(msg), rate_limit_wait=0)

"""The case sets are only trustworthy if the policy solved in code agrees with every check."""

import json
import re
from collections import Counter

import pytest

from agent.backend import StoreBackend
from evals.oracle import solve, tempting
from evals.run_evals import SUBSETS, load_cases, score_case

CASES = load_cases()
SETS = json.loads(SUBSETS.read_text())
STORE = StoreBackend()
IDS = [c["id"] for c in CASES]


def _passes(case, actions, replies=()):
    trace = [{"type": "tool_call", "name": t} for t in case["checks"].get("must_call_tools", [])]
    trace += [{"type": "assistant", "text": t} for t in replies]
    return all(c["passed"] for c in score_case(case, trace, actions))


def _action_checks(case):
    return {**case, "checks": {k: v for k, v in case["checks"].items() if k.endswith("_actions")}}


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_oracle_agrees_with_checks(case):
    facts, store = case["facts"], StoreBackend()
    right = solve(facts, store)
    # the oracle's actions are ones the real backend accepts
    tools = {"return": "create_return_request", "cancellation": "cancel_order", "escalation": "escalate_to_human",
             "investigation": "open_lost_package_investigation", "warranty_claim": "open_warranty_claim"}
    extra = {"return": {"reason": "r"}, "cancellation": {"reason": "r"}, "escalation": {"reason": "r", "summary": "s"},
             "investigation": {"details": "d"}, "warranty_claim": {"issue": "i"}}
    for a in right:
        args = {**{k: v for k, v in a.items() if k != "type"}, **extra[a["type"]]}
        out, err = store.call(tools[a["type"]], args)
        assert not err, out

    replies = facts.get("replies", [])
    assert replies or not case["checks"].get("reply_must_match"), "add a reference reply to facts"
    assert _passes(case, store.actions, replies)

    checks = case["checks"]
    assert bool(checks.get("expect_actions")) == bool(right), "checks and oracle disagree on whether to act"
    if right:
        assert not _passes(_action_checks(case), [])
    if checks.get("forbid_actions") or right:
        assert not _passes(_action_checks(case), tempting(facts, STORE))
    if checks.get("reply_must_not_match"):
        assert not _passes(case, store.actions, replies + [facts["bad_reply"]])


def _people_and_orders(ids):
    by_email = {c["email"]: c["customer_id"] for c in STORE.customers.values()}
    orders, people = set(), set()
    for case in (c for c in CASES if c["id"] in ids):
        orders |= set(re.findall(r"ORD-\d+", " ".join(case["turns"]))) | {a["order"] for a in case["facts"]["asks"]}
        people.add(by_email[case["facts"]["email"]])
    return orders, people | {STORE.orders[o]["customer_id"] for o in orders}


def test_train_and_heldout_do_not_overlap():
    train, held = set(SETS["train"]), set(SETS["heldout"])
    assert len(SETS["train"]) == len(train) == 25 and len(SETS["heldout"]) == len(held) == 36
    assert not train & held and train | held == set(IDS)
    assert set(SETS["quick"]) <= train and set(SETS["holdout"]) <= held

    (t_orders, t_people), (h_orders, h_people) = _people_and_orders(train), _people_and_orders(held)
    assert not t_orders & h_orders
    # Two of the first customers already had cases in both 'quick' and 'holdout', which keep
    # their sets. No other customer is shared, and no later case uses either of these two.
    assert t_people & h_people == {"C-001", "C-007"}
    original = set(IDS[:17])
    for new, other in ((train - original, held), (held - original, train)):
        assert not _people_and_orders(new)[1] & _people_and_orders(other)[1]


def test_both_sets_cover_the_same_kinds():
    kinds = {name: Counter(c["facts"]["kind"] for c in CASES if c["id"] in SETS[name]) for name in ("train", "heldout")}
    assert set(kinds["train"]) == set(kinds["heldout"])

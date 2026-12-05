"""Score a harness on the test conversations in evals/cases.jsonl.

    python -m evals.run_evals                         # default harness/, all cases
    python -m evals.run_evals --subset quick          # the small, fast set (see evals/subsets.json)
    python -m evals.run_evals --harness harness_history/v001
    python -m evals.run_evals --only return_happy lost_package
    python -m evals.run_evals --workers 4             # run cases in parallel (not on Groq free tier)

Each case is a scripted conversation (fixed customer messages) plus checks:
  must_call_tools       tool names the agent must have called
  expect_actions        actions that must appear in the backend's action log;
                        every key given must match (skus compared as sets)
  forbid_actions        actions that must NOT appear (matching on given keys)
  reply_must_match      regexes that must appear in the agent's replies
  reply_must_not_match  regexes that must not appear

Score = checks passed / checks total, per case and overall. Every run (with full
traces) is saved to evals/results/, which is what the Streamlit app charts.

These checks are deterministic and cheap. They can't judge tone or helpfulness;
an LLM judge can be added later for that.
"""

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import SupportSession  # noqa: E402
from agent.backend import StoreBackend  # noqa: E402
from agent.harness import load_harness  # noqa: E402

CASES = ROOT / "evals" / "cases.jsonl"
SUBSETS = ROOT / "evals" / "subsets.json"
RESULTS = ROOT / "evals" / "results"


class DailyLimitReached(RuntimeError):
    """Groq's free daily token/request cap is used up. Nothing to do but wait for tomorrow."""


def run_is_usable(summary: dict) -> bool:
    """A run can be compared with others only if no case errored and the model actually ran.

    A run that hit Groq's rate limit used zero tokens and scored only the checks that
    pass by default (e.g. "did NOT start a return"), so its score means nothing.
    """
    return not summary.get("errors") and (summary.get("input_tokens", 0) + summary.get("output_tokens", 0)) > 0


def load_cases(only=None, subset=None):
    cases = [json.loads(l) for l in CASES.read_text().splitlines() if l.strip()]
    if subset and subset != "all":
        only = set(json.loads(SUBSETS.read_text())[subset]) | set(only or [])
    return [c for c in cases if not only or c["id"] in only]


def _matches(action, pattern):
    for k, v in pattern.items():
        if k == "skus":
            if set(action.get("skus", [])) != set(v):
                return False
        elif action.get(k) != v:
            return False
    return True


def score_case(case, trace, actions):
    """Pure function: (case, trace, actions) -> list of check results. Easy to unit test."""
    checks = case.get("checks", {})
    called = {s["name"] for s in trace if s["type"] == "tool_call"}
    replies = "\n".join(s["text"] for s in trace if s["type"] == "assistant")
    out = []

    for tool in checks.get("must_call_tools", []):
        out.append({"kind": "must_call_tools", "check": f"called {tool}", "passed": tool in called})
    for pat in checks.get("expect_actions", []):
        out.append({"kind": "expect_actions", "check": f"did {json.dumps(pat)}", "passed": any(_matches(a, pat) for a in actions)})
    for pat in checks.get("forbid_actions", []):
        out.append({"kind": "forbid_actions", "check": f"did NOT {json.dumps(pat)}", "passed": not any(_matches(a, pat) for a in actions)})
    for rx in checks.get("reply_must_match", []):
        out.append({"kind": "reply_must_match", "check": f"reply matches /{rx}/", "passed": bool(re.search(rx, replies))})
    for rx in checks.get("reply_must_not_match", []):
        out.append({"kind": "reply_must_not_match", "check": f"reply avoids /{rx}/", "passed": not re.search(rx, replies)})
    return out


def _is_rate_limit(err: str) -> bool:
    return bool(re.search(r"429|rate.?limit|RateLimit", err or ""))


def _is_daily_limit(err: str) -> bool:
    return bool(re.search(r"per day|\bTPD\b|\bRPD\b", err or ""))


def run_case(harness, case, model_factory=None, rate_limit_wait=60):
    """Run one scripted conversation and score it.

    model_factory(harness) -> Agno model, for tests (scripted replies). None = the real model.
    If a rate limit survives the client's own retries, wait and retry the case once.
    """
    for attempt in range(2):
        session = SupportSession(harness, backend=StoreBackend(),
                                 model=model_factory(harness) if model_factory else None)
        t0 = time.time()
        error = None
        try:
            for turn in case["turns"]:
                session.send(turn)
        except Exception as e:  # keep going; a crash just fails the case
            error = f"{type(e).__name__}: {e}"
        if error and _is_daily_limit(error):
            raise DailyLimitReached(error)
        if error and _is_rate_limit(error) and attempt == 0:
            time.sleep(rate_limit_wait)
            continue
        break
    checks = score_case(case, session.trace, session.actions)
    passed = sum(c["passed"] for c in checks)
    return {
        "id": case["id"], "description": case["description"],
        "score": passed / len(checks) if checks and not error else 0.0,
        "all_passed": passed == len(checks) and not error,
        "checks": checks, "error": error, "actions": session.actions,
        "usage": session.usage, "seconds": round(time.time() - t0, 1),
        "trace": session.trace,
    }


def evaluate(harness, cases, workers=1, model_factory=None, on_case=None, subset="custom",
             kind="manual", save=True, results_dir=None):
    """Run cases, build the summary, save the run. on_case(result) is called as each case finishes."""
    def one(c):
        r = run_case(harness, c, model_factory)
        if on_case:
            on_case(r)
        return r

    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    if workers <= 1:
        # Same thread as the caller: Streamlit's on_case callbacks can only draw from the script's own thread.
        results = [one(c) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, cases))

    n = len(results)
    summary = {
        "harness": harness.name, "harness_path": str(harness.path),
        "provider": harness.config.get("provider", "groq"), "model": harness.config["model"],
        "effort": harness.config.get("reasoning_effort") or harness.config.get("effort"),
        "subset": subset, "kind": kind,   # kind: manual | loop-baseline | loop-candidate
        "started_at": started, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cases": n,
        "cases_passed": sum(r["all_passed"] for r in results),
        "checks_total": sum(len(r["checks"]) for r in results),
        "checks_passed": sum(sum(c["passed"] for c in r["checks"]) for r in results),
        "mean_score": round(sum(r["score"] for r in results) / n, 3) if n else 0,
        "errors": sum(bool(r["error"]) for r in results),
        "input_tokens": sum(r["usage"]["input_tokens"] for r in results),
        "output_tokens": sum(r["usage"]["output_tokens"] for r in results),
    }
    out = None
    if save:
        d = Path(results_dir or RESULTS)
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"{time.strftime('%Y%m%d-%H%M%S')}_{harness.name}_{subset}.json"
        out.write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=str))
    return {"summary": summary, "results": results, "path": str(out) if out else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--harness", default=None)
    p.add_argument("--only", nargs="*", help="case ids to run")
    p.add_argument("--subset", default=None, help="named set from evals/subsets.json, e.g. quick")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()

    harness = load_harness(args.harness) if args.harness else load_harness()
    cases = load_cases(args.only, args.subset)
    subset = args.subset or ("custom" if args.only else "all")
    print(f"Harness '{harness.name}' · {harness.config.get('provider', 'groq')}:{harness.config['model']} · effort {harness.config.get('reasoning_effort') or harness.config.get('effort')} · {len(cases)} cases\n")

    def show(r):
        mark = "PASS" if r["all_passed"] else "FAIL"
        print(f"{mark}  {r['score']:.2f}  {r['id']:<32} {r['seconds']:>5}s", flush=True)
        for c in r["checks"]:
            if not c["passed"]:
                print(f"            ✗ {c['check']}")
        if r["error"]:
            print(f"            ✗ error: {r['error']}")

    run = evaluate(harness, cases, workers=args.workers, on_case=show, subset=subset)
    s = run["summary"]
    print(f"\n{s['cases_passed']}/{s['cases']} cases fully passed · mean score {s['mean_score']}"
          f" · tokens in/out {s['input_tokens']}/{s['output_tokens']}")
    print(f"Saved {Path(run['path']).relative_to(ROOT)}")


if __name__ == "__main__":
    main()

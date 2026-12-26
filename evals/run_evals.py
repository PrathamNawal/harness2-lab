"""Score a harness on the test conversations in evals/cases.jsonl.

    python -m evals.run_evals                         # default harness/, all cases
    python -m evals.run_evals --subset quick          # the small, fast set (see evals/subsets.json)
    python -m evals.run_evals --harness harness_history/v001
    python -m evals.run_evals --only return_happy lost_package
    python -m evals.run_evals --workers 4             # run cases in parallel (not on Groq free tier)
    python -m evals.run_evals --provider local --model gpt-oss-20b --repeats 3 --seed 1
    python -m evals.run_evals --repeats 3 --shard 2/8       # this machine's part of the case x repeat pairs
    python -m evals.run_evals merge shard*.json -o run.json # join all the parts into one normal run

Each case is a scripted conversation (fixed customer messages) plus checks:
  must_call_tools       tool names the agent must have called
  expect_actions        actions that must appear in the backend's action log;
                        every key given must match (skus compared as sets)
  forbid_actions        actions that must NOT appear (matching on given keys)
  reply_must_match      regexes that must appear in the agent's replies
  reply_must_not_match  regexes that must not appear

Reply text is normalised before the wording checks (Unicode dashes, spaces and curly quotes).

Score = checks passed / checks total, per case and overall. Every run (with full
traces) is saved to evals/results/, which is what the Streamlit app charts.

With repeats, "results" holds one entry per case and repeat. Finished ones are also written
to a progress file as they complete, so a killed run continues where it stopped.

These checks are deterministic and cheap. They can't judge tone or helpfulness;
an LLM judge can be added later for that.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import (LOCAL_TEMPERATURE, SupportSession, build_model, local_url, model_name,  # noqa: E402
                         provider_name, with_model)
from agent.backend import StoreBackend  # noqa: E402
from agent.harness import load_harness  # noqa: E402
from evals.stats import outcomes, pass_rate  # noqa: E402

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
    return not summary.get("shard") and not summary.get("errors") and (summary.get("input_tokens", 0) + summary.get("output_tokens", 0)) > 0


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


_QUOTES = str.maketrans("\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f", "\'\'\'\'\"\"\"\"")


def normalise(text):
    """Plain ASCII punctuation for the wording checks: models write "5\u20117 days" for "5-7 days"."""
    out = []
    for ch in unicodedata.normalize("NFKC", text):
        kind = unicodedata.category(ch)
        out.append("-" if kind == "Pd" or ch in "\u2212\u2043" else " " if kind == "Zs" else ch)
    return "".join(out).translate(_QUOTES)


def score_case(case, trace, actions):
    """Pure function: (case, trace, actions) -> list of check results. Easy to unit test."""
    checks = case.get("checks", {})
    called = {s["name"] for s in trace if s["type"] == "tool_call"}
    replies = normalise("\n".join(s["text"] for s in trace if s["type"] == "assistant"))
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


def run_case(harness, case, model_factory=None, rate_limit_wait=60, seed=None):
    """Run one scripted conversation and score it.

    model_factory(harness) -> Agno model, for tests (scripted replies). None = the real model.
    If a rate limit survives the client's own retries, wait and retry the case once.
    """
    for attempt in range(2):
        model = model_factory(harness) if model_factory else None
        if model is None and seed is not None and provider_name(harness) == "local":
            model = build_model(harness, seed=seed)
        session = SupportSession(harness, backend=StoreBackend(), model=model)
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


def _digest(*parts):
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def _fingerprint(harness, cases):
    """Hashes of everything that shapes an answer or its score."""
    files = sorted(p for d in ("agent", "data") for p in (ROOT / d).rglob("*") if p.is_file() and p.suffix != ".pyc")
    config = {k: v for k, v in harness.config.items() if k not in ("name", "provider", "model", "local_model")}
    return {"harness": _digest(harness.system_prompt, harness.memory, json.dumps(harness.tools, sort_keys=True),
                               json.dumps(config, sort_keys=True)),
            "cases": _digest(json.dumps(sorted(cases, key=lambda c: c["id"]), sort_keys=True)),
            "code": _digest(*(p.read_text(errors="replace") for p in [*files, Path(__file__)]))}


def _run_key(harness, cases, seed):
    """Changes whenever anything that shapes an answer changes, so old progress is never reused."""
    files = sorted(p for d in ("agent", "data") for p in (ROOT / d).rglob("*") if p.is_file() and p.suffix != ".pyc")
    config = {k: v for k, v in harness.config.items() if k not in ("name", "local_model")}
    return _digest(harness.system_prompt, harness.memory, json.dumps(harness.tools, sort_keys=True),
                   json.dumps(config, sort_keys=True), model_name(harness),
                   local_url() if provider_name(harness) == "local" else "", str(seed),
                   json.dumps(cases, sort_keys=True), *(p.read_text(errors="replace") for p in files))


def _load_progress(path):
    """{(case_id, repeat): result} from a progress file. A line cut off by a kill is ignored."""
    done = {}
    if not path.exists():
        return done
    text = path.read_text()
    for line in text.splitlines():
        try:
            r = json.loads(line)
            done[r["id"], r["repeat"]] = r
        except (ValueError, KeyError, TypeError):
            continue
    if text and not text.endswith("\n"):
        with path.open("a") as f:
            f.write("\n")
    return done


def _served_models():
    """What the local server says it has loaded (it may ignore the name we ask for)."""
    try:
        with urllib.request.urlopen(local_url().rstrip("/") + "/models", timeout=5) as r:
            return [m["id"] for m in json.load(r)["data"]]
    except Exception:
        return None


def evaluate(harness, cases, workers=1, model_factory=None, on_case=None, subset="custom",
             kind="manual", save=True, results_dir=None, repeats=1, seed=None, resume=True, shard=None):
    """Run every case `repeats` times, build the summary, save the run.

    on_case(result) is called as each case-repeat finishes (never two at once).
    seed: local provider only; repeat i uses seed + i.
    resume: if saving, reuse case-repeats that an interrupted or errored run of the same
    thing already finished. Errored ones are always run again.
    shard: (i, n), 1-based: run only every n-th case-repeat, to be joined later by merge().
    """
    d = Path(results_dir or RESULTS)
    progress, done = None, {}
    hashes = _fingerprint(harness, cases)
    local = provider_name(harness) == "local"
    if save:
        key = _digest(json.dumps(hashes), provider_name(harness), model_name(harness), local_url() if local else "", str(seed), str(shard))
        progress = d / ".progress" / f"{key}.jsonl"
        progress.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            done = _load_progress(progress)
        else:
            progress.unlink(missing_ok=True)
    lock = threading.Lock()

    def one(job):
        repeat, c = job
        r = done.get((c["id"], repeat))
        fresh = r is None
        if fresh:
            s = None if seed is None else seed + repeat
            r = {**run_case(harness, c, model_factory, seed=s), "repeat": repeat, "seed": s}
        with lock:
            if fresh and progress and not r["error"]:
                with progress.open("a") as f:
                    f.write(json.dumps(r, default=str) + "\n")
            if on_case:
                on_case(r)
        return r

    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    jobs = [(i, c) for i in range(repeats) for c in cases]
    if shard:
        i, total = shard
        if not 1 <= i <= total:
            raise ValueError(f"shard {i}/{total}: need 1 <= i <= n")
        jobs = jobs[i - 1::total]
    if workers <= 1:
        # Same thread as the caller: Streamlit's on_case callbacks can only draw from the script's own thread.
        results = [one(j) for j in jobs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(one, jobs))

    head = {
        "harness": harness.name, "harness_path": str(harness.path),
        "provider": provider_name(harness), "model": model_name(harness),
        "effort": harness.config.get("reasoning_effort") or harness.config.get("effort"),
        "subset": subset, "kind": kind,   # kind: manual | loop-baseline | loop-candidate
        "started_at": started, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "repeats": repeats, "seed": seed, "case_ids": [c["id"] for c in cases], "hashes": hashes,
    }
    if shard:
        head["shard"] = f"{shard[0]}/{shard[1]}"
    if local:
        temperature = harness.config.get("temperature")
        head.update(base_url=local_url(), served_models=_served_models(),
                    temperature=LOCAL_TEMPERATURE if temperature is None else temperature)
    summary = _summarise(head, results)
    out = None
    if save:
        part = f"_shard{shard[0]}of{shard[1]}" if shard else ""
        stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{harness.name}_{subset}{part}"
        out, i = d / f"{stem}.json", 1
        while out.exists():
            i += 1
            out = d / f"{stem}_{i}.json"
        _write(out, summary, results)
        if not summary["errors"]:
            progress.unlink(missing_ok=True)   # complete: the next run starts fresh
    return {"summary": summary, "results": results, "path": str(out) if out else None}


def _summarise(head, results):
    n = len(results)
    errors = sum(bool(r["error"]) for r in results)
    by_id = {}
    for r in results:
        by_id.setdefault(r["id"], []).append(r["all_passed"])
    return {
        **head,
        "cases": len(by_id),
        "cases_passed": sum(all(reps) for reps in by_id.values()),  # passed in every repeat
        "pass_rate": (round(pass_rate(outcomes({"results": results})), 3)
                      if n and not errors and not head.get("shard") else None),
        "checks_total": sum(len(r["checks"]) for r in results),
        "checks_passed": sum(sum(c["passed"] for c in r["checks"]) for r in results),
        "mean_score": round(sum(r["score"] for r in results) / n, 3) if n else 0,
        "errors": errors,
        "input_tokens": sum(r["usage"]["input_tokens"] for r in results),
        "output_tokens": sum(r["usage"]["output_tokens"] for r in results),
    }


def _write(out, summary, results):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=str))
    os.replace(tmp, out)


def merge(paths, out=None):
    """Join shard files into one normal run (same shape as evaluate() returns).

    Refuses shards that are not parts of the same measurement, and duplicate or missing case-repeats.
    """
    if not paths:
        raise ValueError("no shard files")
    shards = [json.loads(Path(p).read_text()) for p in paths]
    first = shards[0]["summary"]
    same = ("hashes", "provider", "model", "served_models", "temperature", "seed", "repeats", "subset", "case_ids")
    for path, s in zip(paths, shards):
        for k in same:
            if "hashes" not in s["summary"] or s["summary"].get(k) != first.get(k):
                raise ValueError(f"{path}: '{k}' differs from {paths[0]}: {s['summary'].get(k)!r} != {first.get(k)!r}")
    found = {}
    for path, s in zip(paths, shards):
        for r in s["results"]:
            if (r["id"], r["repeat"]) in found:
                raise ValueError(f"{path}: duplicate case-repeat {(r['id'], r['repeat'])}")
            found[r["id"], r["repeat"]] = r
    wanted = [(c, i) for i in range(first["repeats"]) for c in first["case_ids"]]
    missing = [k for k in wanted if k not in found]
    if missing or len(found) != len(wanted):
        raise ValueError(f"missing {len(missing)} case-repeats, e.g. {missing[:5]}; {len(found)} found, {len(wanted)} expected")
    results = [found[k] for k in wanted]
    head = {k: v for k, v in first.items() if k != "shard"}
    head["started_at"] = min(s["summary"]["started_at"] for s in shards)
    head["finished_at"] = max(s["summary"]["finished_at"] for s in shards)
    summary = _summarise(head, results)
    if out:
        _write(out, summary, results)
    return {"summary": summary, "results": results, "path": str(out) if out else None}


def _shard(text):
    i, _, n = text.partition("/")
    if not (i.isdigit() and n.isdigit() and 1 <= int(i) <= int(n)):
        raise argparse.ArgumentTypeError("expected i/n with 1 <= i <= n, e.g. 2/8")
    return int(i), int(n)


def _merge_command(argv):
    p = argparse.ArgumentParser(prog="python -m evals.run_evals merge")
    p.add_argument("files", nargs="+")
    p.add_argument("-o", "--out", required=True)
    args = p.parse_args(argv)
    try:
        s = merge(args.files, args.out)["summary"]
    except (ValueError, OSError) as e:
        sys.exit(f"merge refused: {e}")
    print(f"{s['cases']} cases × {s['repeats']} · pass rate {s['pass_rate']} · errors {s['errors']} · saved {args.out}")


def main():
    if sys.argv[1:2] == ["merge"]:
        return _merge_command(sys.argv[2:])
    p = argparse.ArgumentParser()
    p.add_argument("--harness", default=None)
    p.add_argument("--only", nargs="*", help="case ids to run")
    p.add_argument("--subset", default=None, help="named set from evals/subsets.json, e.g. quick")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1, help="times to run each case")
    p.add_argument("--provider", choices=["groq", "anthropic", "local"], help="override config.json for this run")
    p.add_argument("--model", help="override the model name for this run")
    p.add_argument("--seed", type=int, help="local provider: repeat i uses seed+i")
    p.add_argument("--fresh", action="store_true", help="ignore progress from an interrupted run")
    p.add_argument("--shard", type=_shard, help="i/n: run only this part of the case x repeat pairs")
    p.add_argument("--results-dir", help="where to save (default evals/results)")
    args = p.parse_args()

    harness = load_harness(args.harness) if args.harness else load_harness()
    harness = with_model(harness, args.provider, args.model)
    cases = load_cases(args.only, args.subset)
    subset = args.subset or ("custom" if args.only else "all")
    print(f"Harness '{harness.name}' · {provider_name(harness)}:{model_name(harness)} · effort {harness.config.get('reasoning_effort') or harness.config.get('effort')} · {len(cases)} cases × {args.repeats}\n")

    def show(r):
        mark = "PASS" if r["all_passed"] else "FAIL"
        print(f"{mark}  {r['score']:.2f}  {r['id']:<32} {r['seconds']:>5}s"
              + (f"  (repeat {r['repeat']})" if args.repeats > 1 else ""), flush=True)
        for c in r["checks"]:
            if not c["passed"]:
                print(f"            ✗ {c['check']}")
        if r["error"]:
            print(f"            ✗ error: {r['error']}")

    run = evaluate(harness, cases, workers=args.workers, on_case=show, subset=subset,
                   repeats=args.repeats, seed=args.seed, resume=not args.fresh,
                   shard=args.shard, results_dir=args.results_dir)
    s = run["summary"]
    print(f"\n{s['cases_passed']}/{s['cases']} cases fully passed · mean score {s['mean_score']}"
          f" · pass rate {s['pass_rate']} · tokens in/out {s['input_tokens']}/{s['output_tokens']}")
    print(f"Saved {run['path']}")


if __name__ == "__main__":
    main()

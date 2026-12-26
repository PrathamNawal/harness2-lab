"""The one place the heldout set is used: score two harness versions on it, once.

    python -m loop.final_check --before v000 --after live --subset heldout --repeats 3 --provider local

Both versions go to evaluate(jobs) together (loop/evaluator.py), which runs them
interleaved, so a slow or drifting server affects both alike. The verdict (rates and the 95% paired interval, no per-case results) is saved to
loop_runs/final_check-<hash>.json. Asking again for the same comparison prints the saved
verdict instead of running it twice; a paused check carries on where it stopped.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import model_name, with_model  # noqa: E402
from agent.harness import load_harness  # noqa: E402
from evals import run_evals as R  # noqa: E402
from evals.stats import outcomes, paired_diff, pass_rate  # noqa: E402
from loop import proposer as P  # noqa: E402
from loop import versions as V  # noqa: E402
from loop.evaluator import EvalUnreliable, LocalEvaluator, scored  # noqa: E402
from loop.outer_loop import _write_json  # noqa: E402

SEED = 5000


def resolve(name: str, root: Path) -> tuple[str, Path]:
    """(version id, folder) for "live" or a version id. The id recorded is never the word "live"."""
    history = Path(root) / "harness_history"
    if name != "live":
        return name, history / name
    live = Path(root) / "harness"
    files = V.set_name(V.read_files(live), "")
    for m in reversed(V.list_versions(history)):
        if m["status"] in ("baseline", "accepted") and V.set_name(V.read_files(history / m["id"]), "") == files:
            return m["id"], live
    return "unversioned-" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:8], live


def check(before="v000", after="live", subset="heldout", repeats=3, provider=None, model=None,
          root: Path = ROOT, model_factory=None, seed=SEED, evaluate=None, on_progress=None, remote=False) -> dict:
    root = Path(root)
    if remote:
        provider, model = "local", model or "gpt-oss-20b"
        if evaluate is None:
            from loop.remote import RemoteEvaluator
            evaluate = RemoteEvaluator(model=model)
    (before, a), (after, b) = resolve(before, root), resolve(after, root)
    cases = R.load_cases(subset=subset)
    if not cases:
        raise ValueError(f"No cases in set {subset!r}.")
    ids = [c["id"] for c in cases]
    used_model = model_name(with_model(load_harness(b), provider, model))
    text = [json.dumps([V.set_name(V.read_files(f), "") for f in (a, b)], sort_keys=True),
            json.dumps(cases, sort_keys=True), str(repeats), str(seed), used_model]
    check_id = "final_check-" + hashlib.sha256("\0".join(text).encode()).hexdigest()[:10]
    out = root / "loop_runs" / f"{check_id}.json"
    if out.exists():
        saved = json.loads(out.read_text())
        if saved["status"] == "done":
            return saved
    out.parent.mkdir(parents=True, exist_ok=True)
    verdict = {"id": check_id, "status": "paused", "reason": "interrupted", "created_at": V.now(), "before": before,
               "after": after, "subset": subset, "repeats": repeats, "cases": len(cases), "model": used_model}
    _write_json(out, verdict)

    done, total = [0], 2 * repeats * len(cases)

    def progress(j, r):
        done[0] += 1
        if on_progress:
            on_progress(done[0], total)

    evaluate = evaluate or LocalEvaluator(out.with_suffix(""), model_factory=model_factory, provider=provider,
                                          model=model, seed=seed, subset=subset, on_case=progress)
    try:
        runs, errors = scored(evaluate, [(a, ids, repeats), (b, ids, repeats)])
        if errors:
            raise EvalUnreliable(next(iter(errors.values())))
    except Exception as e:
        if not (isinstance(e, (R.DailyLimitReached, P.QuotaExceeded, EvalUnreliable)) or type(e).__name__ == "BenchFailed"):
            raise
        verdict["reason"] = str(e)[:400]
        _write_json(out, verdict)
        return verdict

    was, now = outcomes(runs[0]), outcomes(runs[1])
    diff, low, high = paired_diff(was, now)
    verdict.update(status="done", reason="", before_rate=pass_rate(was), after_rate=pass_rate(now),
                   diff=diff, low=low, high=high,
                   verdict="better" if low > 0 else "worse" if high < 0 else "no clear difference")
    _write_json(out, verdict)
    return verdict


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--before", default="v000")
    a.add_argument("--after", default="live")
    a.add_argument("--subset", default="heldout")
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--provider", choices=["groq", "anthropic", "local"])
    a.add_argument("--model")
    a.add_argument("--remote", action="store_true", help="score on the free GitHub runners (loop/remote.py)")
    a.add_argument("--seed", type=int, default=SEED)
    v = check(**vars(a.parse_args()), on_progress=lambda d, t: print(f"{d}/{t}", flush=True))
    print(json.dumps(v, indent=2))
    sys.exit(0 if v["status"] == "done" else 2)


if __name__ == "__main__":
    main()

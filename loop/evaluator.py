"""How the loop gets eval answers: evaluate(jobs) -> one {"results": [...]} per job.

A job is (harness folder, case ids, repeats). Each result is what evals.run_evals.run_case
returns (id, all_passed, score, error, checks, trace, actions, usage) plus "repeat".
LocalEvaluator runs them here; anything with the same call (e.g. one that sends the jobs
to remote runners) can be passed to Loop(evaluate=...) and final_check.check(evaluate=...).
"""

import json
import zlib
from pathlib import Path

from agent.agent import with_model
from agent.harness import load_harness
from evals import run_evals as R
from loop import proposer as P


class EvalUnreliable(RuntimeError):
    """An eval hit errors, so its score can't be compared."""


class LocalEvaluator:
    """Runs jobs on this machine with H1's evaluate(), one case run at a time.

    The jobs are interleaved (case by case across jobs), so a slow or drifting server hits
    all of them alike. Every finished case run is saved under `work`, so calling again after
    a kill repeats at most the one that was in flight.
    """

    def __init__(self, work: Path, model_factory=None, provider=None, model=None, seed=1000,
                 subset="custom", on_case=None):
        self.work, self.model_factory, self.seed, self.subset = Path(work), model_factory, seed, subset
        self.provider, self.model, self.on_case = provider, model, on_case

    def __call__(self, jobs: list) -> list[dict]:
        units = []
        for j, (folder, ids, repeats) in enumerate(jobs):
            harness = with_model(load_harness(folder), self.provider, self.model)
            cases = R.load_cases(only=set(ids))
            # its own seed per case set, so a screen is never just a replay inside the full eval
            seed = self.seed + zlib.crc32(",".join(sorted(ids)).encode()) % 100000
            units += [(rep, k, j, harness, case, seed + rep) for rep in range(repeats) for k, case in enumerate(cases)]
        out = [{"results": []} for _ in jobs]
        # alternate which job goes first on each case
        for rep, k, j, harness, case, seed in sorted(units, key=lambda u: (u[0], u[1], (u[2] + u[0] + u[1]) % len(jobs))):
            result = {**self._one(harness, case, seed), "repeat": rep}
            out[j]["results"].append(result)
            if self.on_case:
                self.on_case(j, result)
        return out

    def _one(self, harness, case, seed) -> dict:
        folder = self.work / R._run_key(harness, [case], seed)
        for p in folder.glob("*.json"):
            run = json.loads(p.read_text())
            if not run["summary"]["errors"]:
                return run["results"][0]
        run = R.evaluate(harness, [case], model_factory=self.model_factory, subset=self.subset, kind="loop",
                         seed=seed, results_dir=folder)
        result = run["results"][0]
        if result["error"] and P.is_quota(result["error"]):
            raise P.QuotaExceeded(f"agent: {result['error'][:300]}")
        return result


def scored(evaluate, jobs: list) -> tuple[list[dict], dict]:
    """Run jobs, giving errored ones a second go. Returns (runs, {job index: error text})."""
    runs = list(evaluate(jobs))
    errored = lambda: [i for i, run in enumerate(runs) if any(r.get("error") for r in run["results"])]
    again = errored()
    if again:
        for i, run in zip(again, evaluate([jobs[i] for i in again])):
            runs[i] = run
    errors = {}
    for i in range(len(jobs)):
        error = next((r["error"] for r in runs[i]["results"] if r.get("error")), None)
        if error:
            if P.is_quota(error):
                raise P.QuotaExceeded(f"agent: {error[:300]}")
            errors[i] = error
        elif len(runs[i]["results"]) != len(jobs[i][1]) * jobs[i][2]:
            errors[i] = f"{len(runs[i]['results'])} results for {len(jobs[i][1]) * jobs[i][2]} case runs"
    return runs, errors

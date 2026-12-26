"""What a GitHub runner executes for loop/remote.py (see .github/workflows/bench.yml).

    python -m evals.bench_shard run 3        # score shard 3 of the jobs in bench/jobs.json
    python -m evals.bench_shard join DIR     # join all shards into bench/result-<k>.json and bench/status.json
"""

import json
import sys
from pathlib import Path

from agent.agent import with_model
from agent.harness import load_harness
from evals.run_evals import evaluate, load_cases, merge, run_is_usable

BENCH = Path("bench")


def run(shard: int, out=Path("shard")):
    spec = json.loads((BENCH / "jobs.json").read_text())
    for k, job in enumerate(spec["jobs"]):
        harness = with_model(load_harness(Path(job["harness"])), "local", spec["model"])
        for attempt in range(3):  # finished case-repeats are kept; only errored ones run again
            r = evaluate(harness, load_cases(job["cases"]), workers=spec.get("workers", 2), repeats=job["repeats"], seed=spec["seed"],
                         shard=(shard, spec["shards"]), results_dir=out / str(k), subset="bench", kind="bench",
                         on_case=lambda r: print(k, r["id"], r["repeat"], r.get("score"), r.get("error"), flush=True))
            if not r["summary"].get("errors"):
                break


def join(shards: Path):
    spec = json.loads((BENCH / "jobs.json").read_text())
    try:
        for k in range(len(spec["jobs"])):
            newest = [max(d.glob(f"{k}/*.json"), key=lambda p: p.stat().st_mtime) for d in sorted(shards.iterdir()) if any(d.glob(f"{k}/*.json"))]
            r = merge(newest, BENCH / f"result-{k}.json")
            if not run_is_usable(r["summary"]):
                raise ValueError(f"job {k}: {r['summary'].get('errors')} conversations failed to run")
        status = {"state": "done", "reason": ""}
    except Exception as e:
        status = {"state": "failed", "reason": f"{type(e).__name__}: {e}"[:500]}
    (BENCH / "status.json").write_text(json.dumps(status))
    print(status)


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else join(Path(sys.argv[2]))

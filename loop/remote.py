"""Score harnesses on free GitHub runners, each running its own copy of an open model.

One round trip: put the harnesses to score on a throwaway branch `claude/bench-<id>`, let
.github/workflows/bench.yml score them in parallel shards, and read the joined results back from the
same branch. `<id>` is a hash of everything that could change the answer, so asking again for the same
thing reuses the finished branch and a killed loop loses nothing.

    evaluate = RemoteEvaluator(model="gpt-oss-20b")
    evaluate([(Path("harness"), ["return_happy"], 3)])   # -> [{"results": [...]}]
"""

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS_FILES = ("config.json", "system_prompt.md", "tools.json", "memory.md")
CODE = ("agent", "evals/run_evals.py", "evals/stats.py", "evals/bench_shard.py", "evals/cases.jsonl", "evals/subsets.json",
        "data", "loop/remote.py", "scripts/local_model.sh", "requirements.txt", ".github/workflows/bench.yml", ".github/constraints.txt")
TRAILER = os.environ.get("BENCH_COMMIT_TRAILER", "")


class BenchFailed(RuntimeError):
    """The runners did not produce a complete result. Nothing may be scored from it."""


class RunnersFailed(BenchFailed):
    """The runners finished and reported that the run is unusable."""


def git(*args, stdin=None, env=None, cwd=ROOT):
    out = subprocess.run(["git", *args], input=stdin, env={**os.environ, **(env or {})}, cwd=cwd, capture_output=True)
    if out.returncode:
        raise BenchFailed(f"git {args[0]}: {out.stderr.decode()[-400:]}")
    return out.stdout.decode().strip()


class RemoteEvaluator:
    def __init__(self, model="gpt-oss-20b", shards=16, wait_minutes=90, poll=30, remote="origin", log=print):
        self.model, self.shards, self.wait, self.poll, self.remote, self.log = model, shards, wait_minutes * 60, poll, remote, log

    def __call__(self, jobs):
        files = {}
        for k, (folder, _, _) in enumerate(jobs):
            for name in HARNESS_FILES:
                path = Path(folder) / name
                if path.exists():
                    files[f"bench/{k}/{name}"] = path.read_bytes()
        spec = [{"harness": f"bench/{k}", "cases": list(cases), "repeats": repeats} for k, (_, cases, repeats) in enumerate(jobs)]
        code = [git("rev-parse", f"HEAD:{p}") for p in CODE]
        # The label in config.json ("name") does not change behaviour, but keeping it simple is safer than guessing.
        blob = json.dumps([code, self.model, spec, {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())}])
        key = hashlib.sha256(blob.encode()).hexdigest()[:12]
        # The seed follows from the request: a screen and a full run of one harness are separate samples.
        # Harnesses in the same request share seeds, which makes their comparison less noisy.
        files["bench/jobs.json"] = json.dumps({"model": self.model, "shards": self.shards, "seed": int(key[:6], 16),
                                               "jobs": spec}, indent=1).encode()
        for attempt in range(1, 4):
            branch = f"claude/bench-{key}" + (f"-r{attempt}" if attempt > 1 else "")
            if not git("ls-remote", self.remote, f"refs/heads/{branch}"):
                self._push(branch, files)
                self.log(f"sent {sum(len(s['cases']) * s['repeats'] for s in spec)} conversations to {self.shards} runners ({branch})")
            try:
                return self._collect(branch, spec)
            except RunnersFailed as e:  # that branch holds a failed run for good: ask again on a new one
                self.log(f"attempt {attempt} failed: {e}")
                error = e
        raise error

    def _push(self, branch, files):
        """Commit HEAD plus the bench files without touching the working tree or its index."""
        if git("status", "--porcelain", "--", *CODE):
            raise BenchFailed("commit your changes first: the runners score committed code")
        with tempfile.TemporaryDirectory() as tmp:
            env = {"GIT_INDEX_FILE": f"{tmp}/index"}
            git("read-tree", "HEAD", env=env)
            for path, data in files.items():
                git("update-index", "--add", "--cacheinfo", f"100644,{git('hash-object', '-w', '--stdin', stdin=data)},{path}", env=env)
            tree = git("write-tree", env=env)
        message = "Score harness versions on free runners" + (f"\n\n{TRAILER}" if TRAILER else "")
        git("push", "-q", self.remote, f"{git('commit-tree', tree, '-p', 'HEAD', '-m', message)}:refs/heads/{branch}")

    def _collect(self, branch, spec):
        deadline = time.time() + self.wait
        while True:
            git("fetch", "-q", self.remote, f"+refs/heads/{branch}:refs/remotes/{self.remote}/{branch}")
            ref = f"{self.remote}/{branch}"
            if git("ls-tree", ref, "bench/status.json"):
                break
            if time.time() > deadline:
                raise BenchFailed(f"no result on {branch} after {self.wait // 60} minutes")
            time.sleep(self.poll)
        status = json.loads(git("show", f"{ref}:bench/status.json"))
        if status["state"] != "done":
            raise RunnersFailed(f"{branch}: {status['reason']}")
        runs = [json.loads(git("show", f"{ref}:bench/result-{k}.json")) for k in range(len(spec))]
        for run, want in zip(runs, spec):
            got = sorted((r["id"], r["repeat"]) for r in run["results"])
            if got != sorted((c, i) for c in want["cases"] for i in range(want["repeats"])):
                raise BenchFailed(f"{branch}: the results do not cover what was asked")
        return runs

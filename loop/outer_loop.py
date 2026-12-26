"""The Harness² outer loop: the agent's harness improving itself.

    python -m loop.outer_loop --provider local                 # rounds on the 'train' set
    python -m loop.outer_loop --resume 20261226-101500         # continue a killed or paused run

One round:
  1. DIAGNOSE  read the parent's failing cases on the train set (every case run --repeats times)
  2. PROPOSE   an LLM suggests a few different, general harness edits
  3. VALIDATE  apply each to a copy; refuse edits that can't apply or name test data
  4. EVALUATE  screen them on the failing cases plus a few passing ones; only promising
               ones are then run on the whole train set (each step is one batch of jobs)
  5. DECIDE    a candidate clears the bar if the paired 95% interval of (candidate - parent)
               is above zero and no case that always passed now always fails; keep the best

Every run ends 'finished', 'paused' (quota, errors, interrupted: --resume it) or 'failed',
recorded in loop_runs/<run_id>.state.json. Finished case runs and proposals are saved under
loop_runs/<run_id>/, so a resumed run repeats at most the case that was in flight.
The heldout set is refused here; see loop/final_check.py. Output shapes: loop/FORMAT.md.
"""

import argparse
import json
import os
import signal
import sys
import time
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

RUNS = ROOT / "loop_runs"
STAGES = ["diagnose", "propose", "validate", "evaluate", "decide"]
NEVER = ("heldout", "holdout", "all")   # sets the loop must not learn from


def train_cases(subset: str) -> list[dict]:
    if subset in NEVER:
        raise ValueError(f"The loop never runs on {subset!r}; use 'train'.")
    subsets = json.loads(Path(R.SUBSETS).read_text())
    if subset not in subsets:
        raise ValueError(f"No case set named {subset!r} in {R.SUBSETS}.")
    overlap = set(subsets[subset]) & set(subsets.get("heldout", []))
    if overlap:
        raise ValueError(f"Set {subset!r} shares cases with heldout ({len(overlap)}); refusing to load it.")
    return R.load_cases(subset=subset)


def summarise(run: dict) -> dict:
    """The score the loop uses: share of cases fully passed, averaged over repeats."""
    o = outcomes(run)
    tok = lambda k: sum(r["usage"][k] for r in run["results"])
    return {"cases": len(o), "cases_passed": sum(all(v) for v in o.values()), "mean_score": round(pass_rate(o), 3),
            "repeats": max(len(v) for v in o.values()), "errors": 0,
            "input_tokens": tok("input_tokens"), "output_tokens": tok("output_tokens")}


def _write_json(path: Path, data):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    os.replace(tmp, path)


class Loop:
    """Holds paths and injectable parts, so tests can run it with scripted models in a temp folder."""

    def __init__(self, root: Path = ROOT, model_factory=None, llm=P.call_llm, on_event=None, evaluate=None):
        self.root = Path(root)
        self.live = self.root / "harness"
        self.history = self.root / "harness_history"
        self.runs = self.root / "loop_runs"
        self.results = self.root / "evals" / "results"
        self.model_factory = model_factory   # None = the real model from config.json
        self.llm = llm                       # the proposer's LLM call
        self.on_event = on_event
        self.evaluate = evaluate             # evaluate(jobs) -> runs, see loop/evaluator.py; None = run here
        self.run_id = None
        self.state = None
        self._logged = set()

    # ----- event log and run state -----
    @staticmethod
    def _key(ev):
        return tuple(ev.get(k) for k in ("type", "iteration", "version", "stage", "kind", "case", "repeat"))

    def emit(self, type_, **data):
        ev = {"t": V.now(), "run_id": self.run_id, "type": type_, **data}
        if self._key(ev) in self._logged:   # already written before the run was interrupted
            return
        self._logged.add(self._key(ev))
        with open(self.runs / f"{self.run_id}.jsonl", "a") as f:
            f.write(json.dumps(ev, default=str) + "\n")
        if self.on_event:
            self.on_event(ev)

    def _save_state(self, status=None, reason=""):
        if status:
            self.state.update(status=status, reason=reason)
        self.state["updated_at"] = V.now()
        _write_json(self.runs / f"{self.run_id}.state.json", self.state)

    def _end(self, status, reason="", text=""):
        self._save_state(status, text)
        if status != "finished":
            self.emit("stopped", status=status, reason=reason, text=text)
        self.emit("loop_end", live=V.live_version(self.history), status=status)

    def interrupt(self, why="Interrupted."):
        """Mark the running run paused (used by the signal handler)."""
        if self.state and self.state["status"] == "running":
            self._end("paused", "interrupted", why)

    def _reopen(self, run_id):
        """Load a run to continue it: drop its old ending from the log, then replay onto it."""
        self.run_id = run_id
        self.state = json.loads((self.runs / f"{run_id}.state.json").read_text())
        log = self.runs / f"{run_id}.jsonl"
        events = [e for e in read_run(run_id, self.runs) if e["type"] not in ("stopped", "loop_end")]
        tmp = log.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(e, default=str) + "\n" for e in events))
        os.replace(tmp, log)
        self._logged = {self._key(e) for e in events if e["type"] != "resumed"}

    # ----- evals -----
    def _harness(self, vid):
        p = self.state["params"]
        return with_model(load_harness(self.history / vid), p["provider"], p["model"])

    def _batch(self, kind, wanted, cases):
        """Score several versions in one evaluate(jobs) call. wanted: [(iteration, vid)].

        Returns {vid: run}. A candidate that errored again after a resume is left out."""
        if not wanted:
            return {}
        p = self.state["params"]
        repeats = p["screen_repeats"] if kind == "loop-screen" else p["repeats"]
        ids = [c["id"] for c in cases]
        for i, vid in wanted:
            self.emit("eval_start", version=vid, kind=kind, iteration=i, cases=ids)

        def case_done(j, r):
            i, vid = wanted[j]
            self.emit("case_done", version=vid, iteration=i, kind=kind, case=r["id"], repeat=r.get("repeat", 0),
                      score=r["score"], passed=r["all_passed"], error=r["error"],
                      failed=[c["check"] for c in r["checks"] if not c["passed"]],
                      tools=[s["name"] for s in r["trace"] if s["type"] == "tool_call"])

        evaluate = self.evaluate or LocalEvaluator(
            self.runs / self.run_id / "cases", model_factory=self.model_factory, provider=p["provider"],
            model=p["model"], seed=p["seed"], subset=p["subset"], on_case=case_done)
        started = V.now()
        runs, errors = scored(evaluate, [(self.history / vid, ids, repeats) for _, vid in wanted])
        again, out = [], {}
        for j, (i, vid) in enumerate(wanted):
            key = f"{kind}-{vid}"
            if j in errors:
                if key in self.state["errored"] and kind != "loop-baseline":
                    why = f"{vid} errored again after a resume, so it is set aside without a verdict."
                    V.save_meta({**V.load_meta(vid, self.history), "status": "error", "decision": why}, self.history)
                    self.emit("proposal_invalid", iteration=i, version=vid, text=why)
                else:
                    again.append((key, f"{vid} errored twice: {errors[j][:200]}"))
                continue
            for r in runs[j]["results"]:
                case_done(j, r)   # a no-op for those already logged as they finished
            run, path = runs[j], None
            summary = summarise(run)
            if kind != "loop-screen":
                path = self._save_eval(vid, run, summary, kind, cases, started)
            self.emit("eval_done", version=vid, kind=kind, iteration=i, summary=summary,
                      result_path=str(path) if path else None)
            out[vid] = run
        if again:
            self.state["errored"] += [k for k, _ in again if k not in self.state["errored"]]
            raise EvalUnreliable("; ".join(t for _, t in again))
        return out

    def _save_eval(self, vid, run, summary, kind, cases, started):
        """Write a full eval where the app charts it, and note it on the version."""
        p = self.state["params"]
        harness, res = self._harness(vid), run["results"]
        self.results.mkdir(parents=True, exist_ok=True)
        path = self.results / f"{self.run_id}_{vid}_{p['subset']}.json"
        full = {**summary, "harness": harness.name, "harness_path": str(harness.path), "model": model_name(harness),
                "subset": p["subset"], "kind": kind, "started_at": started, "finished_at": V.now(),
                "pass_rate": summary["mean_score"], "mean_score": round(sum(r["score"] for r in res) / len(res), 3),
                "checks_total": sum(len(r["checks"]) for r in res),
                "checks_passed": sum(sum(c["passed"] for c in r["checks"]) for r in res)}
        _write_json(path, {"summary": full, "results": res})
        meta = V.load_meta(vid, self.history)
        meta["scores"][p["subset"]] = {**summary, "result_path": str(path),
                                       "key": R._run_key(harness, cases, p["seed"])}
        V.save_meta(meta, self.history)
        return path

    def _baseline(self, vid, cases):
        """The starting version's full eval: reuse a saved one of exactly the same thing, else run it."""
        p = self.state["params"]
        if "reused" not in self.state:
            saved = V.load_meta(vid, self.history)["scores"].get(p["subset"], {})
            path = saved.get("result_path")
            ok = (path and Path(path).exists() and saved.get("repeats") == p["repeats"]
                  and saved.get("key") == R._run_key(self._harness(vid), cases, p["seed"])
                  and R.run_is_usable(json.loads(Path(path).read_text())["summary"]))
            self.state["reused"] = path if ok else None
            self._save_state()
        if self.state["reused"]:
            run = json.loads(Path(self.state["reused"]).read_text())
            self.emit("eval_reused", version=vid, kind="loop-baseline", summary=summarise(run),
                      result_path=self.state["reused"])
            return run
        return self._batch("loop-baseline", [(0, vid)], cases)[vid]

    # ----- the loop -----
    def run(self, iterations=3, subset="train", repeats=3, screen_repeats=1, screen_passing=3, candidates=3,
            provider=None, model=None, seed=1000, resume=None, remote=False):
        """Start a run, or continue one with resume=RUN_ID (its saved settings are used)."""
        self.runs.mkdir(parents=True, exist_ok=True)
        if resume:
            self._reopen(resume)
            if self.state["status"] == "finished":
                return self.run_id
            cases = train_cases(self.state["params"]["subset"])
        else:
            cases = train_cases(subset)   # refuse before anything is written
            self.run_id = time.strftime("%Y%m%d-%H%M%S")
            n = 1
            while (self.runs / f"{self.run_id}.state.json").exists():
                n += 1
                self.run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{n}"
            self._logged = set()
            V.ensure_baseline(self.live, self.history)
            for m in V.list_versions(self.history):     # a run stopped midway leaves these behind
                if m["status"] == "evaluating":
                    m["status"] = "abandoned"
                    V.save_meta(m, self.history)
            if remote:   # the runners serve their own copy of this open model
                provider, model = "local", model or "gpt-oss-20b"
            params = dict(remote=remote, iterations=iterations, subset=subset, repeats=repeats, screen_repeats=screen_repeats,
                          screen_passing=screen_passing, candidates=candidates, provider=provider, model=model,
                          seed=seed)
            self.state = {"run_id": self.run_id, "status": "running", "reason": "", "params": params,
                          "start": V.live_version(self.history), "versions": {}, "errored": []}
        self._save_state("running")
        try:
            if self.evaluate is None and self.state["params"].get("remote"):
                from loop.remote import RemoteEvaluator
                self.evaluate = RemoteEvaluator(model=self.state["params"]["model"])
            if resume:
                if V.live_version(self.history) not in {self.state["start"], *self.state["versions"].values()}:
                    raise RuntimeError("The live harness moved on since this run; start a new run instead.")
                with open(self.runs / f"{self.run_id}.jsonl", "a") as f:
                    f.write(json.dumps({"t": V.now(), "run_id": self.run_id, "type": "resumed",
                                        "text": "Resumed."}) + "\n")
            self._rounds(cases)
            self._end("finished")
        except (R.DailyLimitReached, P.QuotaExceeded) as e:
            self._end("paused", "quota", f"Model quota or server unavailable; resume later. ({e})")
        except EvalUnreliable as e:
            self._end("paused", "eval_errors", str(e))
        except Exception as e:  # recorded, then surfaced
            if P.is_quota(e):
                self._end("paused", "quota", f"{type(e).__name__}: {e}")
            elif type(e).__name__ == "BenchFailed":   # the remote runners gave no complete result
                self._end("paused", "eval_errors", str(e))
            else:
                self._end("failed", "error", f"{type(e).__name__}: {e}")
                raise
        return self.run_id

    def _rounds(self, cases):
        p = self.state["params"]
        parent = self.state["start"]
        self.emit("loop_start", subset=p["subset"], parent=parent, cases=[c["id"] for c in cases],
                  model=model_name(self._harness(parent)), proposer_model=P.PROPOSER_MODEL,
                  **{k: p[k] for k in ("iterations", "repeats", "screen_repeats", "candidates")})
        parent_run = self._baseline(parent, cases)
        rejected, attempt = [], 0
        for rnd in range(1, p["iterations"] + 1):
            po = outcomes(parent_run)
            failing = [c for c, v in po.items() if not all(v)]
            if not failing:
                self.emit("converged", version=parent, text="Every case in this set passes every time.")
                return
            first = attempt + 1
            self.emit("stage", iteration=first, round=rnd, stage="diagnose", parent=parent,
                      parent_score=summarise(parent_run)["mean_score"], failing=failing,
                      text=f"{len(failing)} of {len(po)} cases fail on {parent} at least once.")
            self.emit("stage", iteration=first, round=rnd, stage="propose", text="Asking the proposer for fixes…")
            prop = self._proposal(rnd, parent, parent_run, rejected)
            if "invalid" in prop:
                attempt += 1
                self.emit("proposal_invalid", iteration=attempt, round=rnd, text=prop["invalid"])
                continue
            valid = []
            for j, cand in enumerate(prop["candidates"]):
                attempt += 1
                self.emit("proposal", iteration=attempt, round=rnd, diagnosis=prop["diagnosis"],
                          usage=prop["usage"] if j == 0 else {}, **cand)
                vid = self._validate(rnd, j, attempt, prop["diagnosis"], cand, parent, rejected)
                if vid:
                    valid.append({"i": attempt, "vid": vid, "cand": cand})
            parent, parent_run = self._judge(rnd, valid, parent, parent_run, cases, rejected)

    def _proposal(self, rnd, parent, parent_run, rejected) -> dict:
        saved = self.runs / self.run_id / f"proposal-{rnd}.json"
        if saved.exists():
            return json.loads(saved.read_text())
        files = V.read_files(self.history / parent)
        for tries_left in (1, 0):
            try:
                prop = P.propose(files, parent_run, rejected, llm=self.llm, n=self.state["params"]["candidates"])
                break
            except P.InvalidProposal as e:
                if not tries_left:
                    prop = {"invalid": str(e)}
        saved.parent.mkdir(parents=True, exist_ok=True)
        _write_json(saved, prop)
        return prop

    def _validate(self, rnd, j, i, diagnosis, cand, parent, rejected) -> str | None:
        """Write the candidate's harness folder. Returns its version id, or None if it is refused."""
        self.emit("stage", iteration=i, round=rnd, stage="validate", text="Applying the edits to a copy of the harness…")
        slot = f"{rnd}.{j}"
        vid = self.state["versions"].get(slot)
        if not vid:
            vid = self.state["versions"][slot] = V.next_id(self.history)
            self._save_state()
        parent_files = V.read_files(self.history / parent)
        meta = {"id": vid, "parent": parent, "status": "evaluating", "created_at": V.now(), "iteration": i,
                "loop_run": self.run_id, "change_summary": cand["change_summary"], "diagnosis": diagnosis,
                "hypothesis": cand["hypothesis"], "edits": cand["edits"], "scores": {}}
        if (self.history / vid / "meta.json").exists():
            old = V.load_meta(vid, self.history)
            meta.update(created_at=old["created_at"], scores=old["scores"])
        try:
            if any(cand["edits"] == r["edits"] for r in rejected):
                raise P.InvalidProposal("Same edits as an idea already rejected.")
            new_files = V.set_name(P.apply_edits(parent_files, cand["edits"]), vid)
            if not V.diff(parent_files, new_files):
                raise P.InvalidProposal("The edits change nothing.")
            V.write_files(self.history / vid, new_files)
            load_harness(self.history / vid)        # must still load
        except (P.InvalidProposal, ValueError, KeyError, TypeError) as e:
            V.write_files(self.history / vid, V.set_name(parent_files, vid))
            V.save_meta({**meta, "status": "invalid", "error": str(e)}, self.history)
            self.emit("proposal_invalid", iteration=i, round=rnd, version=vid, text=str(e))
            rejected.append({"change_summary": cand["change_summary"], "why": f"invalid: {e}", "edits": cand["edits"]})
            return None
        V.save_meta(meta, self.history)
        self.emit("candidate", iteration=i, round=rnd, version=vid, parent=parent, diff=V.diff(parent_files, new_files))
        return vid

    def _judge(self, rnd, valid, parent, parent_run, cases, rejected):
        """Screen, evaluate and decide a round's candidates. Returns the (possibly new) parent and its run."""
        if not valid:
            return parent, parent_run
        p = self.state["params"]
        po = outcomes(parent_run)
        failing = [c for c in cases if not all(po[c["id"]])]
        passing = [c for c in cases if all(po[c["id"]])]
        start = (rnd - 1) * p["screen_passing"]
        sample = [passing[(start + k) % len(passing)] for k in range(min(p["screen_passing"], len(passing)))]
        screen = [c for c in cases if c in failing or c in sample]
        for v in valid:
            self.emit("stage", iteration=v["i"], round=rnd, stage="evaluate", version=v["vid"],
                      text=f"Screening {v['vid']} on {len(screen)} of {len(cases)} cases…")

        results, promising = [], valid   # results: (candidate, run, screened_out, why not)
        if len(screen) < len(cases):
            runs = self._batch("loop-screen", [(v["i"], v["vid"]) for v in valid], screen)
            promising = []
            for v in valid:
                if v["vid"] not in runs:
                    continue
                so = outcomes(runs[v["vid"]])
                diff, low, high = paired_diff({c: po[c] for c in so}, so)
                dead = [c for c in so if all(po[c]) and not any(so[c])]
                ok = diff > 0 and not dead
                self.emit("screen", iteration=v["i"], version=v["vid"], promising=ok, diff=diff, low=low,
                          high=high, cases=list(so))
                if ok:
                    promising.append(v)
                else:
                    why = (f"Screen: it broke {', '.join(dead)}." if dead else
                           f"Screen: no gain on the screen cases ({diff:+.3f}).")
                    results.append((v, runs[v["vid"]], True, why))

        runs = self._batch("loop-candidate", [(v["i"], v["vid"]) for v in promising], cases)
        cleared = {}
        for v in promising:
            if v["vid"] not in runs:
                continue
            co = outcomes(runs[v["vid"]])
            diff, low, high = paired_diff(po, co)
            dead = [c for c in co if all(po[c]) and not any(co[c])]
            gain = f"pass rate {diff:+.3f}, 95% interval {low:+.3f} to {high:+.3f}"
            if low > 0 and not dead:
                cleared[v["vid"]] = (diff, gain)
            why = (f"It broke {', '.join(dead)}, which always passed ({gain})." if dead else
                   f"Better: {gain}." if low > 0 else f"Not clearly better: {gain}.")
            results.append((v, runs[v["vid"]], False, why))
        best = max(cleared, key=lambda vid: cleared[vid][0], default=None)

        kept = None
        for v, run, screened_out, why in sorted(results, key=lambda x: x[0]["i"]):
            if v["vid"] in cleared and v["vid"] != best:
                why = f"Cleared the bar ({cleared[v['vid']][1]}), but {best} was better."
            self._decide(v, parent, parent_run, run, rejected, v["vid"] == best, why, screened_out)
            if v["vid"] == best:
                kept = run
        return (best, kept) if best else (parent, parent_run)

    def _decide(self, v, parent, parent_run, run, rejected, keep, why, screened_out):
        i, vid = v["i"], v["vid"]
        self.emit("stage", iteration=i, stage="decide", text="Comparing scores…")
        co = outcomes(run)
        shared = {"results": [r for r in parent_run["results"] if r["id"] in co]}
        cs, ps, po = summarise(run), summarise(shared), outcomes(shared)
        diff, low, high = paired_diff(po, co)
        fixed = sorted(c for c in co if all(co[c]) and not all(po[c]))
        broken = sorted(c for c in co if all(po[c]) and not all(co[c]))
        V.save_meta({**V.load_meta(vid, self.history), "status": "accepted" if keep else "rejected", "decision": why,
                     "parent_score": ps["mean_score"], "score": cs["mean_score"], "interval": [low, high]}, self.history)
        if keep:
            V.promote(vid, self.live, self.history)
        else:
            rejected.append({"change_summary": v["cand"]["change_summary"], "why": why, "broke": broken,
                             "edits": v["cand"]["edits"]})
        self.emit("decision", iteration=i, version=vid, parent=parent, accepted=keep, text=why,
                  parent_score=ps["mean_score"], score=cs["mean_score"], diff=diff, low=low, high=high,
                  fixed=fixed, broken=broken, screened_out=screened_out,
                  parent_tokens=ps["input_tokens"] + ps["output_tokens"],
                  tokens=cs["input_tokens"] + cs["output_tokens"])


def read_run(run_id: str, runs: Path = RUNS) -> list[dict]:
    out = []
    for line in (Path(runs) / f"{run_id}.jsonl").read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:   # a line cut off by a kill
            continue
    return out


def list_runs(runs: Path = RUNS) -> list[str]:
    return sorted((p.stem for p in Path(runs).glob("*.jsonl")), reverse=True) if Path(runs).exists() else []


def _show(ev):
    t = ev["type"]
    if t == "stage":
        print(f"\n[{ev['iteration']}] {ev['stage'].upper():<9} {ev.get('text', '')}")
    elif t == "case_done":
        print(f"      {'PASS' if ev['passed'] else 'FAIL'} {ev['case']} (repeat {ev['repeat']})")
    elif t == "proposal":
        print(f"      diagnosis: {ev['diagnosis']}\n      change:    {ev['change_summary']}")
    elif t == "candidate":
        for d in ev["diff"]:
            print("\n".join("      " + l for l in d["diff"].splitlines()))
    elif t in ("decision", "proposal_invalid", "converged", "stopped"):
        mark = {True: "KEPT", False: "REJECTED"}.get(ev.get("accepted"), t.upper())
        print(f"   => {mark}: {ev.get('text', '')}")
    elif t in ("eval_done", "eval_reused"):
        s = ev["summary"]
        print(f"      {ev['version']}: {s['cases_passed']}/{s['cases']} always pass, pass rate {s['mean_score']}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--rounds", "--iterations", type=int, default=3, dest="iterations")
    a.add_argument("--subset", default="train")
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--screen-repeats", type=int, default=1)
    a.add_argument("--screen-passing", type=int, default=3)
    a.add_argument("--candidates", type=int, default=3)
    a.add_argument("--provider", choices=["groq", "anthropic", "local"], help="agent model provider")
    a.add_argument("--model", help="agent model name")
    a.add_argument("--remote", action="store_true", help="score on the free GitHub runners (loop/remote.py)")
    a.add_argument("--seed", type=int, default=1000)
    a.add_argument("--resume", metavar="RUN_ID")
    args = vars(a.parse_args())

    loop = Loop(on_event=_show)

    def stop(signum, frame):
        loop.interrupt(f"Stopped by signal {signum}. Continue with --resume {loop.run_id}.")
        sys.stdout.flush()
        os._exit(2)   # the agent library swallows KeyboardInterrupt, so leave at once
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    run_id = loop.run(**args)
    print(f"\nRun {run_id}: {loop.state['status']}. {loop.state['reason']}")
    sys.exit(0 if loop.state["status"] == "finished" else 2)


if __name__ == "__main__":
    main()

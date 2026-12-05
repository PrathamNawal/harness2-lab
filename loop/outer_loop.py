"""The Harness² outer loop: the agent's harness improving itself.

    python -m loop.outer_loop                       # 3 iterations on the 'quick' eval subset
    python -m loop.outer_loop --iterations 5 --subset quick
    python -m loop.outer_loop --subset all          # slower, uses far more of Groq's daily quota

One iteration, in five stages (the same five you see in the Streamlit app):

  1. DIAGNOSE  read the parent version's failing eval cases
  2. PROPOSE   an LLM (the proposer) explains the root cause and suggests 1-3 small edits
  3. VALIDATE  apply the edits to a copy; reject edits that can't apply or break the rules
  4. EVALUATE  run the same eval cases on the candidate harness
  5. DECIDE    keep it if the score went up (or held with 15%+ fewer tokens), else reject

Kept versions become the live harness/ and the parent of the next iteration.
Every version is saved in harness_history/, every eval in evals/results/, and
every event of a loop run in loop_runs/<run_id>.jsonl (the app replays these).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.harness import load_harness  # noqa: E402
from evals.run_evals import DailyLimitReached, evaluate, load_cases, run_is_usable  # noqa: E402
from loop import proposer as P  # noqa: E402
from loop import versions as V  # noqa: E402

RUNS = ROOT / "loop_runs"
STAGES = ["diagnose", "propose", "validate", "evaluate", "decide"]
TOKEN_SAVING_TO_KEEP = 0.15


class EvalUnreliable(RuntimeError):
    """An eval hit errors (usually rate limits), so its score can't be compared."""


class Loop:
    """Holds paths and injectable parts, so tests can run it with scripted models in a temp folder."""

    def __init__(self, root: Path = ROOT, model_factory=None, llm=P.call_llm, on_event=None):
        self.root = Path(root)
        self.live = self.root / "harness"
        self.history = self.root / "harness_history"
        self.runs = self.root / "loop_runs"
        self.results = self.root / "evals" / "results"
        self.model_factory = model_factory   # None = the real model from config.json
        self.llm = llm                       # the proposer's LLM call
        self.on_event = on_event
        self.run_id = None

    # ----- event log -----
    def emit(self, type_, **data):
        ev = {"t": V.now(), "run_id": self.run_id, "type": type_, **data}
        with open(self.runs / f"{self.run_id}.jsonl", "a") as f:
            f.write(json.dumps(ev, default=str) + "\n")
        if self.on_event:
            self.on_event(ev)
        return ev

    # ----- helpers -----
    def _eval(self, vid, cases, subset, kind, iteration):
        harness = load_harness(self.history / vid)
        self.emit("eval_start", version=vid, kind=kind, iteration=iteration, cases=[c["id"] for c in cases])
        run = evaluate(harness, cases, model_factory=self.model_factory, subset=subset, kind=kind,
                       results_dir=self.results,
                       on_case=lambda r: self.emit("case_done", version=vid, iteration=iteration, case=r["id"],
                                                   score=r["score"], passed=r["all_passed"], error=r["error"],
                                                   failed=[c["check"] for c in r["checks"] if not c["passed"]],
                                                   tools=[s["name"] for s in r["trace"] if s["type"] == "tool_call"]))
        s = run["summary"]
        meta = V.load_meta(vid, self.history)
        meta["scores"][subset] = {k: s[k] for k in ("mean_score", "cases_passed", "cases", "checks_passed",
                                                     "checks_total", "input_tokens", "output_tokens", "errors")}
        meta["scores"][subset]["result_path"] = run["path"]
        V.save_meta(meta, self.history)
        self.emit("eval_done", version=vid, kind=kind, iteration=iteration, summary=s, result_path=run["path"])
        return run

    def _parent_run(self, vid, subset, cases):
        """The parent's eval on this subset: reuse the saved one if there is one, else run it."""
        meta = V.load_meta(vid, self.history)
        saved = meta["scores"].get(subset, {}).get("result_path")
        if saved and Path(saved).exists():
            run = json.loads(Path(saved).read_text())
            if self._usable(run["summary"]):
                self.emit("eval_reused", version=vid, summary=run["summary"], result_path=saved)
                return run
        run = self._eval(vid, cases, subset, "loop-baseline", 0)
        if not self._usable(run["summary"]):
            raise EvalUnreliable(f"The baseline eval of {vid} hit errors ({self._first_error(run)}), so there is "
                                 "nothing reliable to compare against. Try again when the rate limit resets.")
        return run

    @staticmethod
    def _usable(summary):
        return run_is_usable(summary)

    @staticmethod
    def _first_error(run):
        return next((r["error"] for r in run["results"] if r.get("error")), "unknown error")[:200]

    # ----- the loop -----
    def run(self, iterations=3, subset="quick"):
        self.runs.mkdir(parents=True, exist_ok=True)
        self.run_id = time.strftime("%Y%m%d-%H%M%S")
        V.ensure_baseline(self.live, self.history)
        for m in V.list_versions(self.history):     # a run stopped midway leaves these behind
            if m["status"] == "evaluating":
                m["status"] = "abandoned"
                V.save_meta(m, self.history)

        cases = load_cases(subset=subset)
        parent = V.live_version(self.history)
        self.emit("loop_start", iterations=iterations, subset=subset, parent=parent,
                  cases=[c["id"] for c in cases], model=load_harness(self.live).config["model"],
                  proposer_model=P.PROPOSER_MODEL)
        rejected = []
        try:
            parent_run = self._parent_run(parent, subset, cases)
            for i in range(1, iterations + 1):
                parent_run = self._iteration(i, parent, parent_run, subset, cases, rejected)
                parent = V.live_version(self.history)
                if parent_run["summary"]["cases_passed"] == parent_run["summary"]["cases"]:
                    self.emit("converged", version=parent,
                              text="Every case in this subset passes. Nothing left to fix here; try the full or holdout set.")
                    break
        except DailyLimitReached as e:
            self.emit("stopped", reason="daily_limit", text=f"Groq's daily free quota is used up. Try again tomorrow. ({e})")
        except EvalUnreliable as e:
            self.emit("stopped", reason="eval_errors", text=str(e))
        except Exception as e:  # surface anything else in the UI instead of crashing silently
            self.emit("stopped", reason="error", text=f"{type(e).__name__}: {e}")
            raise
        finally:
            self.emit("loop_end", live=V.live_version(self.history))
        return self.run_id

    def _iteration(self, i, parent, parent_run, subset, cases, rejected):
        ps = parent_run["summary"]
        failing = [r["id"] for r in parent_run["results"] if not r["all_passed"]]
        self.emit("stage", iteration=i, stage="diagnose", parent=parent, parent_score=ps["mean_score"],
                  failing=failing, text=f"{len(failing)} of {ps['cases']} cases fail on {parent}.")
        if not failing:
            return parent_run

        self.emit("stage", iteration=i, stage="propose", text="Asking the proposer model for a fix…")
        parent_files = V.read_files(self.history / parent)
        try:
            prop = P.propose(parent_files, parent_run, rejected, llm=self.llm)
        except P.InvalidProposal as e:
            self.emit("proposal_invalid", iteration=i, text=str(e))
            return parent_run
        self.emit("proposal", iteration=i, diagnosis=prop["diagnosis"], hypothesis=prop["hypothesis"],
                  change_summary=prop["change_summary"], edits=prop["edits"], usage=prop["usage"])

        self.emit("stage", iteration=i, stage="validate", text="Applying the edits to a copy of the harness…")
        vid = V.next_id(self.history)
        try:
            new_files = V.set_name(P.apply_edits(parent_files, prop["edits"]), vid)
            V.write_files(self.history / vid, new_files)
            load_harness(self.history / vid)        # must still load
        except (P.InvalidProposal, ValueError, KeyError) as e:
            V.write_files(self.history / vid, V.set_name(parent_files, vid))
            V.save_meta({"id": vid, "parent": parent, "status": "invalid", "created_at": V.now(), "iteration": i,
                         "loop_run": self.run_id, "change_summary": prop["change_summary"],
                         "diagnosis": prop["diagnosis"], "error": str(e), "scores": {}}, self.history)
            self.emit("proposal_invalid", iteration=i, version=vid, text=str(e))
            rejected.append({"change_summary": prop["change_summary"] + f" [invalid: {e}]"})
            return parent_run
        d = V.diff(parent_files, new_files)
        V.save_meta({"id": vid, "parent": parent, "status": "evaluating", "created_at": V.now(), "iteration": i,
                     "loop_run": self.run_id, "change_summary": prop["change_summary"], "diagnosis": prop["diagnosis"],
                     "hypothesis": prop["hypothesis"], "edits": prop["edits"], "scores": {}}, self.history)
        self.emit("candidate", iteration=i, version=vid, parent=parent, diff=d)

        self.emit("stage", iteration=i, stage="evaluate", version=vid, text=f"Running {len(cases)} eval cases on {vid}…")
        cand_run = self._eval(vid, cases, subset, "loop-candidate", i)
        cs = cand_run["summary"]

        self.emit("stage", iteration=i, stage="decide", text="Comparing scores…")
        if not self._usable(cs):
            # An eval that hit errors says nothing about the edit: don't keep it, and don't tell the
            # proposer it failed (it may be a good idea). Stop and let the person retry later.
            why = f"Eval hit errors ({self._first_error(cand_run)}). Not judged; try again later."
            meta = V.load_meta(vid, self.history)
            meta.update(status="error", decision=why, parent_score=ps["mean_score"])
            V.save_meta(meta, self.history)
            raise EvalUnreliable(f"{vid}: {why}")
        p_tok, c_tok = ps["input_tokens"] + ps["output_tokens"], cs["input_tokens"] + cs["output_tokens"]
        if cs["mean_score"] > ps["mean_score"]:
            keep, why = True, f"Score went up: {ps['mean_score']:.3f} → {cs['mean_score']:.3f}."
        elif cs["mean_score"] == ps["mean_score"] and p_tok and c_tok <= p_tok * (1 - TOKEN_SAVING_TO_KEEP):
            keep, why = True, f"Same score ({cs['mean_score']:.3f}) with {100 * (1 - c_tok / p_tok):.0f}% fewer tokens."
        elif cs["mean_score"] == ps["mean_score"]:
            keep, why = False, f"No change in score ({cs['mean_score']:.3f}). Not worth a change."
        else:
            keep, why = False, f"Score went down: {ps['mean_score']:.3f} → {cs['mean_score']:.3f}."

        meta = V.load_meta(vid, self.history)
        meta.update(status="accepted" if keep else "rejected", decision=why,
                    parent_score=ps["mean_score"], score=cs["mean_score"])
        V.save_meta(meta, self.history)
        newly_fixed = sorted({r["id"] for r in cand_run["results"] if r["all_passed"]} - {r["id"] for r in parent_run["results"] if r["all_passed"]})
        newly_broken = sorted({r["id"] for r in parent_run["results"] if r["all_passed"]} - {r["id"] for r in cand_run["results"] if r["all_passed"]})
        if keep:
            V.promote(vid, self.live, self.history)
        else:
            rejected.append({"change_summary": prop["change_summary"], "score": cs["mean_score"], "parent_score": ps["mean_score"]})
        self.emit("decision", iteration=i, version=vid, parent=parent, accepted=keep, text=why,
                  parent_score=ps["mean_score"], score=cs["mean_score"], fixed=newly_fixed, broken=newly_broken,
                  parent_tokens=p_tok, tokens=c_tok)
        return cand_run if keep else parent_run


def read_run(run_id: str, runs: Path = RUNS) -> list[dict]:
    p = Path(runs) / f"{run_id}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def list_runs(runs: Path = RUNS) -> list[str]:
    return sorted((p.stem for p in Path(runs).glob("*.jsonl")), reverse=True) if Path(runs).exists() else []


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--iterations", type=int, default=3)
    a.add_argument("--subset", default="quick")
    args = a.parse_args()

    def show(ev):
        t = ev["type"]
        if t == "stage":
            print(f"\n[{ev['iteration']}] {ev['stage'].upper():<9} {ev.get('text', '')}")
        elif t == "case_done":
            print(f"      {'PASS' if ev['passed'] else 'FAIL'} {ev['score']:.2f} {ev['case']}")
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
            print(f"      {ev['version']}: {s['cases_passed']}/{s['cases']} passed, mean {s['mean_score']}")

    Loop(on_event=show).run(args.iterations, args.subset)


if __name__ == "__main__":
    main()

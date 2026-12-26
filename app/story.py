"""Turn a loop run's files into the facts the Self-improvement page tells. No Streamlit here.

Shapes: loop/FORMAT.md. Runs saved by the older loop (no state file, no intervals, no final check)
must keep working, so every newer field is optional.
"""

import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "loop_runs"


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None  # missing, or half-written by a run in progress


def read_events(runs: Path, run_id: str) -> list[dict]:
    out = []
    for line in (Path(runs) / f"{run_id}.jsonl").read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # blank or half-written line
    return out


def final_checks(runs: Path) -> list[dict]:
    """Every final check (before vs after on unseen cases), oldest first."""
    found = [_read_json(p) for p in Path(runs).glob("final_check-*.json")]
    return sorted((f for f in found if f), key=lambda f: f.get("created_at", ""))


def _first(events, kind):
    return next((e for e in events if e["type"] == kind), None)


def run_story(runs: Path, run_id: str, meta_of=lambda version: {}) -> dict:
    """meta_of(version id) -> that version's meta.json, to fill in what an event doesn't say."""
    events = read_events(runs, run_id)
    start = _first(events, "loop_start")
    state = _read_json(Path(runs) / f"{run_id}.state.json") or {}
    stopped = next((e for e in reversed(events) if e["type"] == "stopped"), None)
    end = next((e for e in reversed(events) if e["type"] == "loop_end"), None)

    if state.get("status"):
        status = state["status"]
    elif stopped:
        status = stopped.get("status") or "stopped"  # "stopped": the older loop, which can't resume
    else:
        status = "finished" if end else "running"

    ideas = []
    for i in sorted({e["iteration"] for e in events if e.get("iteration")}):
        evs = [e for e in events if e.get("iteration") == i]
        dec, inv = _first(evs, "decision"), _first(evs, "proposal_invalid")
        prop, cand = _first(evs, "proposal"), _first(evs, "candidate")
        if not (dec or inv or prop or cand):
            continue
        version = (dec or cand or inv or {}).get("version")
        meta = meta_of(version) if version else {}
        prop = prop or {}
        ideas.append({
            "number": len(ideas) + 1, "version": version,
            "outcome": ("kept" if dec["accepted"] else "rejected") if dec else "unusable" if inv else "not judged",
            "change": meta.get("change_summary") or prop.get("change_summary") or "(no summary saved)",
            "diagnosis": meta.get("diagnosis") or prop.get("diagnosis") or "",
            "why": (dec or inv or {}).get("text", "The run stopped before this idea could be tested."),
            "decision": dec, "diff": (cand or {}).get("diff", []),
        })

    before = start["parent"] if start else None
    kept = [x["version"] for x in ideas if x["outcome"] == "kept"]
    after = (end or {}).get("live") or (kept[-1] if kept else before)
    checks = [f for f in final_checks(runs) if f.get("before") == before and f.get("after") == after]
    return {"run_id": run_id, "events": events, "start": start, "status": status,
            "reason": state.get("reason") or (stopped or {}).get("text", ""),
            "resumable": bool(state), "params": state.get("params") or {}, "before": before, "after": after, "ideas": ideas,
            "final": checks[-1] if checks else None}


def pick_default(stories: list[dict]) -> int:
    """Which run to open first: the newest with a measured result, else the newest that tried an idea."""
    for wanted in (lambda s: (s["final"] or {}).get("status") == "done", lambda s: s["ideas"]):
        for i, s in enumerate(stories):
            if wanted(s):
                return i
    return 0

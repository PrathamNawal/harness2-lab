"""Harness versions: every harness the loop has tried, kept as a plain folder.

    harness/                  the LIVE harness (what chat and evals use by default)
    harness_history/
      v000/                   the starting harness (baseline)
        config.json system_prompt.md tools.json memory.md
        meta.json             parent, status, diagnosis, change summary, scores
      v001/                   a candidate the loop proposed (accepted or rejected)
      ...

Accepted versions are copied into harness/, so harness/ is always the best
version so far. Rejected ones stay in the history so you can see what was tried.
"""

import difflib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "harness"
HISTORY = ROOT / "harness_history"
FILES = ["system_prompt.md", "tools.json", "memory.md", "config.json"]


def read_files(folder: Path) -> dict:
    folder = Path(folder)
    return {f: (folder / f).read_text() for f in FILES if (folder / f).exists()}


def write_files(folder: Path, files: dict):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        _write(folder / name, text)


def _write(path: Path, text: str):
    """Replace a file in one step, so a killed run never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def set_name(files: dict, name: str) -> dict:
    """Label a harness with its version id (config.json "name"), so eval results say which version ran."""
    cfg = json.loads(files["config.json"])
    cfg["name"] = name
    return {**files, "config.json": json.dumps(cfg, indent=2) + "\n"}


def load_meta(vid: str, history: Path = HISTORY) -> dict:
    return json.loads((Path(history) / vid / "meta.json").read_text())


def save_meta(meta: dict, history: Path = HISTORY):
    (Path(history) / meta["id"]).mkdir(parents=True, exist_ok=True)
    _write(Path(history) / meta["id"] / "meta.json", json.dumps(meta, indent=2))


def list_versions(history: Path = HISTORY) -> list[dict]:
    history = Path(history)
    if not history.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(history.glob("v*/meta.json"))]


def ensure_baseline(live: Path = LIVE, history: Path = HISTORY) -> dict:
    """Make v000 from the live harness the first time the loop runs."""
    if (Path(history) / "v000" / "meta.json").exists():
        return load_meta("v000", history)
    files = set_name(read_files(live), "v000")
    write_files(Path(history) / "v000", files)
    write_files(live, {"config.json": files["config.json"]})
    meta = {"id": "v000", "parent": None, "status": "baseline", "created_at": now(),
            "change_summary": "Starting harness, written by hand.", "diagnosis": "", "scores": {}}
    save_meta(meta, history)
    return meta


def next_id(history: Path = HISTORY) -> str:
    ids = [int(m["id"][1:]) for m in list_versions(history)]
    return f"v{(max(ids) + 1 if ids else 0):03d}"


def live_version(history: Path = HISTORY) -> str:
    """The newest accepted version (or the baseline)."""
    good = [m["id"] for m in list_versions(history) if m["status"] in ("baseline", "accepted")]
    return good[-1] if good else "v000"


def promote(vid: str, live: Path = LIVE, history: Path = HISTORY):
    """Copy an accepted version into harness/, so it becomes the live harness."""
    for f in FILES:
        src = Path(history) / vid / f
        if src.exists():
            _write(Path(live) / f, src.read_text())


def diff(old: dict, new: dict) -> list[dict]:
    """Per-file unified diffs between two harnesses (only files that changed)."""
    out = []
    for f in FILES:
        a, b = old.get(f, ""), new.get(f, "")
        if f == "config.json":  # ignore the version label itself
            a, b = _without_name(a), _without_name(b)
        if a != b:
            lines = list(difflib.unified_diff(a.splitlines(), b.splitlines(), f"{f} (before)", f"{f} (after)", lineterm="", n=2))
            out.append({"file": f, "diff": "\n".join(lines),
                        "added": sum(l.startswith("+") and not l.startswith("+++") for l in lines),
                        "removed": sum(l.startswith("-") and not l.startswith("---") for l in lines)})
    return out


def _without_name(cfg_text: str) -> str:
    try:
        cfg = json.loads(cfg_text)
    except ValueError:
        return cfg_text
    cfg.pop("name", None)
    return json.dumps(cfg, indent=2)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")

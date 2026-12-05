"""Keep the lab's history on GitHub, so it survives restarts of a hosted app.

Streamlit Community Cloud doesn't promise to keep files an app writes while running,
so every harness version, eval result and loop run would vanish on a reboot. This
module mirrors those folders to a separate branch of the app's own GitHub repo:

    main          the code (Streamlit deploys from here; we never push to it)
    lab-history   harness/, harness_history/, loop_runs/, evals/results/

On start-up the app pulls lab-history; after each loop run or eval run it pushes
one commit with whatever changed. Pushing to a branch the app isn't deployed from
means the push doesn't restart the app.

Turned on by two settings (Streamlit secrets or environment variables):
    GITHUB_TOKEN   a fine-grained token with "Contents: read and write" on this repo only
    GITHUB_REPO    owner/name, e.g. PrathamNawal/harness2-lab
Optional: HISTORY_BRANCH (default lab-history). Without them, history stays on local disk.
"""

import base64
import hashlib
import os
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
STATE_DIRS = ["harness", "harness_history", "loop_runs", "evals/results"]
API = "https://api.github.com"


def _setting(name, default=None):
    try:
        import streamlit as st
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets file, or not running under Streamlit
        pass
    return os.environ.get(name, default)


def enabled() -> bool:
    return bool(_setting("GITHUB_TOKEN") and _setting("GITHUB_REPO"))


def describe() -> str:
    if not enabled():
        return "History is saved on this machine only."
    return f"History is saved to GitHub: `{_setting('GITHUB_REPO')}` branch `{_branch()}`."


def _branch():
    return _setting("HISTORY_BRANCH", "lab-history")


_transport = None  # tests swap in a fake GitHub


def _client():
    return httpx.Client(transport=_transport, base_url=f"{API}/repos/{_setting('GITHUB_REPO')}", timeout=60,
                        headers={"Authorization": f"Bearer {_setting('GITHUB_TOKEN')}",
                                 "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})


def _git_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _local_files(root: Path = ROOT) -> dict[str, bytes]:
    out = {}
    for d in STATE_DIRS:
        for p in sorted((root / d).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(root).as_posix()] = p.read_bytes()
    return out


def _remote_tree(c: httpx.Client):
    """(commit sha, {path: blob sha}) of the history branch, or (None, {}) if it doesn't exist yet."""
    r = c.get(f"/git/ref/heads/{_branch()}")
    if r.status_code == 404:
        return None, {}
    r.raise_for_status()
    head = r.json()["object"]["sha"]
    tree = c.get(f"/git/commits/{head}").json()["tree"]["sha"]
    t = c.get(f"/git/trees/{tree}", params={"recursive": "1"}).json()
    files = {e["path"]: e["sha"] for e in t.get("tree", []) if e["type"] == "blob"}
    return head, files


def pull(root: Path = ROOT) -> int:
    """Download the history branch into the working folder. Returns the number of files written."""
    if not enabled():
        return 0
    with _client() as c:
        _, remote = _remote_tree(c)
        n = 0
        for path, sha in remote.items():
            if not any(path == d or path.startswith(d + "/") for d in STATE_DIRS):
                continue
            dest = root / path
            if dest.exists() and _git_sha(dest.read_bytes()) == sha:
                continue
            blob = c.get(f"/git/blobs/{sha}").json()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(base64.b64decode(blob["content"]))
            n += 1
        return n


def push(message: str, root: Path = ROOT) -> int:
    """Commit every new or changed history file to the history branch. Returns files pushed."""
    if not enabled():
        return 0
    with _client() as c:
        head, remote = _remote_tree(c)
        local = _local_files(root)
        changed = {p: b for p, b in local.items() if remote.get(p) != _git_sha(b)}
        if not changed:
            return 0
        tree = []
        for path, data in changed.items():
            blob = c.post("/git/blobs", json={"content": base64.b64encode(data).decode(), "encoding": "base64"})
            blob.raise_for_status()
            tree.append({"path": path, "mode": "100644", "type": "blob", "sha": blob.json()["sha"]})
        if head is None:  # first push: start the history branch from main's latest commit
            repo = c.get(f"{API}/repos/{_setting('GITHUB_REPO')}").json()
            head = c.get(f"/git/ref/heads/{repo['default_branch']}").json()["object"]["sha"]
            new_ref = True
        else:
            new_ref = False
        base_tree = c.get(f"/git/commits/{head}").json()["tree"]["sha"]
        t = c.post("/git/trees", json={"base_tree": base_tree, "tree": tree})
        t.raise_for_status()
        commit = c.post("/git/commits", json={"message": message, "tree": t.json()["sha"], "parents": [head]})
        commit.raise_for_status()
        sha = commit.json()["sha"]
        if new_ref:
            c.post("/git/refs", json={"ref": f"refs/heads/{_branch()}", "sha": sha}).raise_for_status()
        else:
            c.patch(f"/git/refs/heads/{_branch()}", json={"sha": sha}).raise_for_status()
        return len(changed)


def push_safely(message: str) -> str:
    """push() for the UI: never raises, returns a short status line."""
    if not enabled():
        return ""
    try:
        n = push(message)
        return f"Saved {n} file{'s' if n != 1 else ''} to GitHub." if n else "GitHub history already up to date."
    except Exception as e:
        return f"⚠️ Couldn't save history to GitHub: {type(e).__name__}: {e}"

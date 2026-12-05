"""Offline test of GitHub history sync against a small in-memory fake of GitHub's git API."""

import base64
import hashlib
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import persist  # noqa: E402

PREFIX = "/repos/me/lab"


class FakeGitHub:
    def __init__(self):
        self.objects = {}   # sha -> ("blob", bytes) | ("tree", {path: sha}) | ("commit", (tree, parent))
        self.refs = {}
        main_tree = self._put("tree", {"README.md": self._put("blob", b"code")})
        self.refs["main"] = self._put("commit", (main_tree, None))

    def _put(self, kind, value):
        sha = hashlib.sha1((kind + repr(value)).encode()).hexdigest()
        if kind == "blob":
            sha = hashlib.sha1(b"blob %d\0" % len(value) + value).hexdigest()
        self.objects[sha] = (kind, value)
        return sha

    def handle(self, req: httpx.Request):
        path, m = req.url.path[len(PREFIX):], req.method
        body = json.loads(req.content) if req.content else {}
        if m == "GET" and path == "":
            return httpx.Response(200, json={"default_branch": "main"})
        if m == "GET" and path.startswith("/git/ref/heads/"):
            b = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={"object": {"sha": self.refs[b]}}) if b in self.refs else httpx.Response(404)
        if m == "GET" and path.startswith("/git/commits/"):
            tree, parent = self.objects[path.rsplit("/", 1)[1]][1]
            return httpx.Response(200, json={"tree": {"sha": tree}})
        if m == "GET" and path.startswith("/git/trees/"):
            files = self.objects[path.rsplit("/", 1)[1]][1]
            return httpx.Response(200, json={"tree": [{"path": p, "sha": s, "type": "blob"} for p, s in files.items()]})
        if m == "GET" and path.startswith("/git/blobs/"):
            data = self.objects[path.rsplit("/", 1)[1]][1]
            return httpx.Response(200, json={"content": base64.b64encode(data).decode()})
        if m == "POST" and path == "/git/blobs":
            return httpx.Response(201, json={"sha": self._put("blob", base64.b64decode(body["content"]))})
        if m == "POST" and path == "/git/trees":
            files = dict(self.objects[body["base_tree"]][1])
            files.update({e["path"]: e["sha"] for e in body["tree"]})
            return httpx.Response(201, json={"sha": self._put("tree", files)})
        if m == "POST" and path == "/git/commits":
            return httpx.Response(201, json={"sha": self._put("commit", (body["tree"], body["parents"][0]))})
        if m == "POST" and path == "/git/refs":
            self.refs[body["ref"].rsplit("/", 1)[1]] = body["sha"]
            return httpx.Response(201, json={})
        if m == "PATCH" and path.startswith("/git/refs/heads/"):
            self.refs[path.rsplit("/", 1)[1]] = body["sha"]
            return httpx.Response(200, json={})
        return httpx.Response(500, json={"unhandled": f"{m} {path}"})


def test_push_then_pull_roundtrip(tmp_path, monkeypatch):
    gh = FakeGitHub()
    monkeypatch.setattr(persist, "_transport", httpx.MockTransport(gh.handle))
    monkeypatch.setattr(persist, "API", "https://api.github.test")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPO", "me/lab")

    a = tmp_path / "a"
    (a / "harness_history" / "v000").mkdir(parents=True)
    (a / "harness_history" / "v000" / "meta.json").write_text('{"id": "v000"}')
    (a / "loop_runs").mkdir()
    (a / "loop_runs" / "r1.jsonl").write_text("{}\n")
    (a / "harness").mkdir()
    (a / "harness" / "memory.md").write_text("- lesson")

    assert persist.push("first", root=a) == 3          # creates lab-history from main
    assert "lab-history" in gh.refs and gh.refs["main"] != gh.refs["lab-history"]
    assert persist.push("again", root=a) == 0          # nothing changed
    (a / "loop_runs" / "r2.jsonl").write_text("{}\n")
    assert persist.push("more", root=a) == 1

    b = tmp_path / "b"                                  # a fresh server after a reboot
    (b / "harness").mkdir(parents=True)
    (b / "harness" / "memory.md").write_text("")
    assert persist.pull(root=b) == 4                    # README.md on the branch is not state, so skipped
    assert (b / "harness" / "memory.md").read_text() == "- lesson"
    assert (b / "loop_runs" / "r2.jsonl").exists()
    assert not (b / "README.md").exists()
    assert persist.pull(root=b) == 0


def test_disabled_without_settings(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert not persist.enabled() and persist.push("x") == 0 and persist.pull() == 0

"""Pinned public sources, fetched anonymously (queue P26). Nothing sent to git can be a credential: no token in
the URL, no helper, no prompt. A private or missing repo makes git exit non-zero, and fetch() raises."""
import os
import subprocess

# OWNER is a placeholder: the real GitHub owner must be filled in before a live fetch.
SOURCES = [
    {"name": "gnomon", "url": "https://github.com/OWNER/gnomon", "ref": "HEAD", "sha": "629d7e1"},
    {"name": "polymechania", "url": "https://github.com/OWNER/polymechania", "ref": "HEAD", "sha": "7c2741d"},
    {"name": "mycel", "url": "https://github.com/OWNER/mycel", "ref": "HEAD", "sha": "81d0afa"},
    # its source is product-upload.zip, which is not a git source and is not fetched here
    {"name": "RabbitHole", "url": "https://github.com/OWNER/RabbitHole", "ref": "refs/pull/1/head", "sha": "dc6512b"},
]
ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "/bin/true"}


def _git(path, *args):
    return ["git", "-c", "credential.helper=", "-C", path, *args]


def fetch(dest, run=subprocess.run):
    """Fetch each source into DEST/<name> at its pinned sha. Raises on any git failure or sha mismatch."""
    for s in SOURCES:
        path = os.path.join(dest, s["name"])
        os.makedirs(path, exist_ok=True)
        steps = [_git(path, "init", "-q"),
                 _git(path, "fetch", "--depth", "1", s["url"], s["ref"]),
                 _git(path, "checkout", "-q", "FETCH_HEAD"),
                 _git(path, "rev-parse", "HEAD")]
        for cmd in steps:
            p = run(cmd, env=ENV, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"{s['name']}: git {' '.join(cmd[5:])} exited {p.returncode}")
            head = p.stdout
        if not head.strip().startswith(s["sha"]):
            raise RuntimeError(f"{s['name']}: checked-out {head.strip()} is not pinned {s['sha']}")

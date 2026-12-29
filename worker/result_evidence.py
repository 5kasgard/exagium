"""Resolve recorded experiment observations. Data only, never a scoring/admission rule.
See experiments/native_result_feedback/PLAN.md and .github/workflows/experiment.yml.
"""
import base64
import hashlib
import json
import math
import os
import re
import subprocess
import time
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate as G

MAX_ARTIFACT = 2_000_000  # experiment.yml record step refuses a larger result/verdict.
HISTORY_CHARS = 200  # split.outcome_line's existing result suffix budget.
ACTOR = re.compile(r"experiment-run([0-9]+)")
NAME = re.compile(r"[a-z0-9_]+")
SHA = re.compile(r"[0-9a-f]{40}")
RESULT_REF = "refs/remotes/origin/router-runs"


def latest(item):
    """Most recent experiment record, not a later administrative close or note."""
    for ordinal in range(len(item.get("runs") or []) - 1, -1, -1):
        row = item["runs"][ordinal]
        if isinstance(row, dict) and ACTOR.fullmatch(str(row.get("worker", ""))):
            return G.event_ref(item, ordinal)
    return None


def locator(q, ref):
    row = G.resolve_event(q, ref)
    if row is None:
        return None
    item = next(i for i in q["items"] if i["id"] == ref["item"])
    exp = item.get("experiment")
    name = exp.get("name") if isinstance(exp, dict) else None
    run = ACTOR.fullmatch(str(row.get("worker", "")))
    if not isinstance(name, str) or not NAME.fullmatch(name) or not run:
        return None
    run_id = run[1]
    # One run records one experiment-item dispatch. Ambiguous replay is not evidence.
    owners = [(i, r) for i in q["items"] for r in (i.get("runs") or [])
              if isinstance(r, dict) and r.get("worker") == row["worker"]
              and r.get("outcome") in ("verdict", "invalid")]
    if len(owners) != 1 or row.get("from") != "scheduled":
        return None
    result = row.get("result")
    if not isinstance(result, str):
        return None
    match = re.match(r"experiment " + re.escape(name) + r": (holds|fails|invalid): ", result)
    if not match:
        return None
    verdict = match[1]
    expected = ("invalid", "escalated") if verdict == "invalid" else ("verdict", "done")
    if (row.get("outcome"), row.get("to")) != expected:
        return None
    folder = f"experiments/{name}/{run_id}"
    suffix = f" (https://github.com/5kasgard/exagium/actions/runs/{run_id}; router-runs {folder})"
    if not result.endswith(suffix):
        return None
    return dict(event=ref, name=name, run_id=run_id, folder=folder, verdict=verdict,
                recorded_reason=result[match.end():-len(suffix)])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def strict_json(raw):
    def object_pairs(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError("duplicate JSON key")
            out[k] = v
        return out
    def constant(_):
        raise ValueError("nonfinite JSON constant")
    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError("nonfinite JSON number")
        return value
    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=constant, parse_float=finite_float)


def observe(q, ref, commit, read):
    """read(commit, fixed_path)->bytes or None; a pinned snapshot, not an execution authority."""
    loc = locator(q, ref)
    if loc is None:
        return dict(event=ref, status="unresolved", reason="event identity or artifact link inconsistent")
    recorded_reason = loc.pop("recorded_reason")
    out = dict(loc, commit=commit)
    if not isinstance(commit, str) or not SHA.fullmatch(commit):
        return dict(out, status="unavailable", reason="no pinned artifact snapshot")
    def blob(filename):
        data = read(commit, loc["folder"] + "/" + filename)
        if data is None:
            return None, None
        if not isinstance(data, bytes) or len(data) > MAX_ARTIFACT:
            raise ValueError("artifact type/size outside record contract")
        return data, strict_json(data)
    try:
        vraw, v = blob("verdict.json")
        if vraw is None:
            return dict(out, status="unavailable", reason="verdict artifact missing")
        out["verdict_sha256"] = sha(vraw)
        if (not isinstance(v, dict) or v.get("name") != loc["name"] or
                v.get("file") != f"experiments/{loc['name']}.py" or
                not isinstance(v.get("verdict"), dict) or v["verdict"].get("verdict") != loc["verdict"] or
                not isinstance(v["verdict"].get("why"), str) or
                v["verdict"]["why"][:300].rstrip("\n") != recorded_reason):
            return dict(out, status="incompatible", reason="artifact identity/verdict mismatch")
        recorded = {"file": v["file"]}
        file_commit = v.get("file_commit")
        if isinstance(file_commit, str) and SHA.fullmatch(file_commit.split(" ", 1)[0]):
            recorded["file_commit"] = file_commit.split(" ", 1)[0]
        source_sha = v.get("content_sha256")
        if isinstance(source_sha, str) and re.fullmatch(r"[0-9a-f]{64}", source_sha):
            recorded["content_sha256"] = source_sha
        out["reported_source"] = recorded
        rraw, result = blob("result.json")
        if rraw is None and loc["verdict"] != "invalid":
            return dict(out, status="unavailable", reason="substantive result artifact missing")
        if rraw is not None:
            out.update(result_sha256=sha(rraw), data=result)
        # "recorded" means the association was resolved; not that the tool was correct.
        return dict(out, status="recorded_invalid" if loc["verdict"] == "invalid" else "recorded")
    except (OSError, ValueError, KeyError, AttributeError, TypeError, RecursionError, UnicodeError):
        return dict(out, status="incompatible", reason="artifact read/format/size error")


def run_git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True)


def snapshot(repo, refresh=False):
    """Read an already present local router-runs ref; never fetch the entire results tree."""
    if refresh:
        raise ValueError("use remote_snapshot for live retrieval")
    try:
        r = run_git(repo, "rev-parse", "--verify", RESULT_REF + "^{commit}")
        s = r.stdout.decode("ascii").strip()
        return s if r.returncode == 0 and SHA.fullmatch(s) else None
    except (OSError, UnicodeError):
        return None


# Initial optional-read deadline: reuse generate.py's existing 120-second
# network request allowance as a total budget, not 120 seconds per artifact.
# This is a conservative trial limit, not evidence of an optimal timeout.
REMOTE_SECONDS = 120
REPOSITORY = "repos/5kasgard/exagium"


def remote_snapshot(repo):
    """Return one pinned commit and a bounded keyless/read-only artifact reader.
    Uses the workflow's existing GitHub read access, not another provider.
    """
    deadline = time.monotonic() + REMOTE_SECONDS
    def get(path, raw=False):
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        args = ["gh", "api", "--method", "GET", REPOSITORY + "/" + path]
        if raw:
            args += ["-H", "Accept: application/vnd.github.raw+json"]
        try:
            r = subprocess.run(args, cwd=repo, capture_output=True, timeout=left)
            return r.stdout if r.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    try:
        ref = get("git/ref/heads/router-runs")
        commit = strict_json(ref)["object"]["sha"] if ref is not None else None
        if not isinstance(commit, str) or not SHA.fullmatch(commit):
            commit = None
    except (KeyError, TypeError, ValueError):
        commit = None

    def reader(revision, path):
        if revision != commit or commit is None:
            return None
        endpoint = "contents/" + path + "?ref=" + commit
        raw = get(endpoint)
        if raw is None:
            return None
        meta = strict_json(raw)
        size = meta.get("size")
        if (meta.get("type") != "file" or meta.get("path") != path or
                type(size) is not int or not 0 <= size <= MAX_ARTIFACT):
            raise ValueError("remote artifact metadata mismatch/size")
        if meta.get("encoding") == "base64":
            body = base64.b64decode("".join(meta["content"].split()), validate=True)
        else:
            body = get(endpoint, raw=True)
            if body is None:
                return None
        git_hash = hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()
        if len(body) != size or meta.get("sha") != git_hash:
            raise ValueError("remote artifact blob mismatch")
        return body
    return commit, reader


def git_read(repo, commit, path):
    if not SHA.fullmatch(commit):
        return None
    obj = commit + ":" + path
    size = run_git(repo, "cat-file", "-s", obj)
    if size.returncode:
        return None
    if int(size.stdout) > MAX_ARTIFACT:
        raise ValueError("artifact exceeds existing record limit")
    r = run_git(repo, "cat-file", "blob", obj)
    return r.stdout if r.returncode == 0 else None


def for_parents(q, parents, repo, refresh=False, pin=None, reader=None):
    """Use the native planner's selected parents; no fetch if there is no experiment observation."""
    refs = [latest(i) for i in q["items"] if i.get("split_from") in parents and i.get("experiment")]
    refs = [r for r in refs if r is not None]
    if not refs:
        return {}
    if refresh and pin is None and reader is None:
        commit, read = remote_snapshot(repo)
    else:
        commit = (pin or snapshot)(repo, refresh)
        read = lambda c, p: (reader or git_read)(repo, c, p)
    return {r["item"]: observe(q, r, commit, read) for r in refs}


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def projection(observation, budget=HISTORY_CHARS):
    """A bounded data view, not truncated JSON. Full content remains queryable via observe."""
    if type(budget) is not int or budget <= 0:
        raise ValueError("positive projection budget required")
    status = observation["status"]
    if status not in ("recorded", "recorded_invalid"):
        return ("artifact " + status + ": " + observation.get("reason", ""))[:budget]
    outcome = observation["verdict"]
    if "data" not in observation:
        return (outcome + " (no result artifact)")[:budget]
    data = observation["data"]
    prefix = outcome + " data:"
    try:
        whole = prefix + compact(data)
        if len(whole) <= budget:
            return whole
        shape = ({"keys": list(data), "count": len(data)} if isinstance(data, dict) else
                 {"type": type(data).__name__, "count": len(data)} if isinstance(data, (list, str)) else
                 {"type": type(data).__name__})
        short = outcome + " data index:" + compact(shape)
        if len(short) <= budget:
            return short
    except (ValueError, TypeError, RecursionError):
        pass
    return (outcome + " (result too large; query exact artifact)")[:budget]


def history_projection(observation, original, budget=HISTORY_CHARS, allow_full=True):
    """Keep the actual verdict reason when data is invalid, unavailable, or too large."""
    shown = projection(observation, budget)
    if allow_full and observation["status"] == "recorded" and shown.startswith(observation["verdict"] + " data:"):
        return shown
    # The exact artifact is retained in the separate observation record.
    # Remove a verbose link only from a recorded experiment sentence.
    old = original.split(" (https://github.com/5kasgard/exagium/actions/runs/", 1)[0]
    tag = " [" + observation["status"]
    if observation.get("run_id"):
        tag += "; run " + observation["run_id"]
    tag += "]"
    if len(tag) >= budget:
        return tag[:budget]
    return old[:budget - len(tag)] + tag


def tracked_references(observations, inventory, items):
    """Exact tracked-path strings in substantive structured observations.

    Observations have passed observe()'s bounded decoding. These are candidate
    references, not facts about a path, instructions, or an access grant.
    """
    if inventory is None:
        return {}
    names = {a["path"] for a in inventory["artifacts"]}
    found = {}
    for iid in items:
        o = observations.get(iid, {})
        if o.get("status") != "recorded" or "data" not in o or not o.get("result_sha256"):
            continue
        stack = [o["data"]]
        seen = set()
        while stack:
            v = stack.pop()
            if isinstance(v, dict):
                stack.extend(reversed([x for pair in v.items() for x in pair]))
            elif isinstance(v, list):
                stack.extend(reversed(v))
            elif isinstance(v, str) and v in names and v not in seen:
                seen.add(v)
                found.setdefault(v, []).append({k: o[k] for k in ("event", "commit", "result_sha256")})
    return found

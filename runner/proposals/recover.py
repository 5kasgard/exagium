"""Recover per-item scores for proposals scored before K125 (queue P44), by replaying their scoring at the commit of
their original propose run and accepting the replay only when its outputs are the original run's, round by round.

    python3 -I recover.py plan PROPOSALS_DIR TASK MAX OUT_JSON      which proposals to try, stratified, capped
    python3 -I recover.py verify PROPOSALS_DIR NAME REPLAY_DIR META_JSON OUT_DIR   compare one replay with its original
    python3 -I recover.py write PROPOSALS_DIR STAGED_DIR             add verified files beside the originals

PROPOSALS_DIR is a checkout of the proposals branch (its proposals/ folder). REPLAY_DIR is one proposal's folder as the
score job of .github/workflows/propose.yml leaves it, run at the original commit (result.json, dev.json, records/).
META_JSON gives the replay's provenance (original run and head, replay commit, software versions).

Acceptance (GPT, Forge Mail #270; pilot 2026-12-26, 17 of 20 optdigits): never the mean alone (two pilot proposals
share a mean of 0.9529 and differ on 52 items). A replay is "verified" only when, for every counter record the original
run kept, the replay has the same record with equal per-round output hashes (reps[].stdout_sha256) and equal input and
weights digests, and its valid, mean, se and ir_per_item are equal. The compiled infer binary's hash is not compared:
it depends on the compiler build, while its outputs do not. A proposal with no original records cannot be verified and
is never written ("unverified"); a mismatch is recorded with its reason and nothing is written for it either.

write never overwrites: a proposal that already has peritem.json is left alone (an identical recovery is a no-op, a
different one a conflict), and the original result.json, dev.txt and records are never touched. Each written
peritem.json gets a recovery.json beside it with the provenance and digests, which store/build.py checks before it
ingests the scores."""
import hashlib
import json
import os
import sys

STATUSES = ("verified", "unverified", "mismatch", "failed")
SUMMARY = ("valid", "mean", "se", "ir_per_item")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(p):
    with open(p, "rb") as f:
        return json.loads(f.read())


def _record_key(filename):
    """records/<candidate>-n<N>-<hash>.json -> "<candidate>-n<N>" (the hash differs between runs)."""
    return filename[:-len(".json")].rsplit("-", 1)[0]


def record_digests(r):
    """What a counter record says about one candidate's run on one input: the per-round output hashes and the input
    and weights digests (the infer binary's own hash is left out on purpose)."""
    ins = r.get("inputs") or {}
    return {"outputs": [x.get("stdout_sha256") for x in r.get("reps") or []],
            "inputs": {k: (v or {}).get("sha256") for k, v in sorted(ins.items()) if k != "infer"}}


def records_in(folder):
    d = os.path.join(folder, "records")
    out = {}
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                out[_record_key(f)] = record_digests(load(os.path.join(d, f)))
    return out


def _peritem_mean(p):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import peritem   # noqa: E402  (runner/proposals/peritem.py)
    scores, _ = peritem.unpack(p)
    return sum(scores) / len(scores) if scores else None


def verify(orig, replay, name, meta):
    """-> (recovery record, peritem bytes or None). orig and replay are folders; nothing is written here."""
    rec = {"name": name, "status": "failed", "reason": "", **{k: meta.get(k) for k in (
        "original_run", "original_head", "replay_commit", "replay_run", "software")}}
    try:
        o = load(os.path.join(orig, "result.json"))
        rec["task"] = o.get("task")
        res = os.path.join(replay, "result.json")
        if not os.path.exists(res):
            rec["reason"] = "the replay left no result.json"; return rec, None
        n = load(res)
        rec["original"] = {k: o.get(k) for k in SUMMARY}
        rec["replayed"] = {k: n.get(k) for k in SUMMARY}
        dev = os.path.join(replay, "dev.json")
        if os.path.exists(dev):
            dj = load(dev)
            rec["split"] = dj.get("split")
            rec["dataset"] = {d["name"]: d["sha256"] for d in dj.get("digests") or []
                              if str(d.get("name", "")).startswith(f"built/{o.get('task')}/")}
        pi = os.path.join(replay, "peritem.json")
        pbytes = open(pi, "rb").read() if os.path.exists(pi) and os.path.getsize(pi) else None
        if pbytes is None:
            rec["reason"] = "the replay produced no per-item scores"; return rec, None
        p = json.loads(pbytes)
        rec["peritem"] = {"sha256": sha(pbytes), "n": p.get("n"), "mean": _peritem_mean(p),
                          "task": p.get("task"), "split": p.get("split")}
        if p.get("task") != o.get("task") or p.get("split") != "dev":
            rec["status"], rec["reason"] = "mismatch", "per-item scores for another task or split"; return rec, None
        if any(rec["original"][k] != rec["replayed"][k] for k in SUMMARY):
            rec["status"], rec["reason"] = "mismatch", "valid, mean, se or ir_per_item differ"; return rec, None
        if rec["peritem"]["mean"] != o.get("mean"):
            rec["status"], rec["reason"] = "mismatch", "per-item scores do not average to the recorded mean"; return rec, None
        od, nd = records_in(orig), records_in(replay)
        rec["rounds"] = {k: {"original": v, "replayed": nd.get(k)} for k, v in od.items()}
        if not od:
            rec["status"], rec["reason"] = "unverified", "the original run kept no counter records to compare"
            return rec, None
        missing = [k for k in od if k not in nd]
        differ = [k for k in od if k in nd and od[k] != nd[k]]
        if missing or differ:
            rec["status"] = "mismatch"
            rec["reason"] = f"records missing from the replay {missing}, or with other outputs or inputs {differ}"
            return rec, None
        rec["status"], rec["reason"] = "verified", f"{len(od)} counter records, every round's outputs equal"
        return rec, pbytes
    except (OSError, ValueError, KeyError, TypeError) as exc:
        rec["status"], rec["reason"] = "failed", f"{type(exc).__name__}: {exc}"[:300]
        return rec, None


def plan(proposals, task, cap):
    """Valid proposals of task with no peritem.json, split into those with original records (worth replaying) and
    those without (never verifiable: listed, not replayed). Spread over time: the cap is taken evenly across runs, so
    one batch samples early and late commits rather than the oldest only."""
    root = os.path.join(proposals, "proposals")
    want, unverifiable = [], []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not name.startswith("prop-") or os.path.exists(os.path.join(d, "peritem.json")):
            continue
        try:
            r = load(os.path.join(d, "result.json"))
        except (OSError, ValueError):
            continue
        if r.get("task") != task or r.get("valid") is not True or r.get("mean") is None:
            continue
        if not all(os.path.exists(os.path.join(d, f)) for f in ("reply.md", "task")):
            continue
        (want if records_in(d) else unverifiable).append(name)
    want.sort(key=lambda n: int(n.split("-")[1]))
    if cap and len(want) > cap:
        step = len(want) / cap
        want = [want[int(i * step)] for i in range(cap)]
    return {"task": task, "cap": cap, "replay": want, "unverifiable": unverifiable}


def write(proposals, staged):
    """Copy each staged verified recovery beside its original, never over anything. -> counts by outcome."""
    counts = {"written": 0, "already": 0, "conflict": 0, "not verified": 0}
    conflicts = []
    for name in sorted(os.listdir(staged)):
        s = os.path.join(staged, name)
        rp = os.path.join(s, "recovery.json")
        if not os.path.exists(rp):
            continue
        rec = load(rp)
        if rec.get("status") != "verified" or not os.path.exists(os.path.join(s, "peritem.json")):
            counts["not verified"] += 1; continue
        pbytes = open(os.path.join(s, "peritem.json"), "rb").read()
        if sha(pbytes) != (rec.get("peritem") or {}).get("sha256"):
            counts["not verified"] += 1; continue
        d = os.path.join(proposals, "proposals", name)
        if not os.path.isdir(d):
            counts["conflict"] += 1; conflicts.append(f"{name}: no such proposal"); continue
        have = os.path.join(d, "peritem.json")
        if os.path.exists(have):
            if sha(open(have, "rb").read()) == sha(pbytes):
                counts["already"] += 1
            else:
                counts["conflict"] += 1; conflicts.append(f"{name}: has other per-item scores")
            continue
        with open(have, "wb") as f:
            f.write(pbytes)
        with open(os.path.join(d, "recovery.json"), "w") as f:
            json.dump(rec, f, indent=1, sort_keys=True)
        counts["written"] += 1
    return counts, conflicts


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "plan" and len(argv) == 6:
        out = plan(argv[2], argv[3], int(argv[4]))
        json.dump(out, open(argv[5], "w"), indent=1)
        print(f"replay {len(out['replay'])}, unverifiable {len(out['unverifiable'])}")
        return 0
    if cmd == "verify" and len(argv) == 7:
        _, _, proposals, name, replay, meta, out = argv
        rec, pbytes = verify(os.path.join(proposals, "proposals", name), replay, name, load(meta))
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        json.dump(rec, open(os.path.join(d, "recovery.json"), "w"), indent=1, sort_keys=True)
        if pbytes is not None:
            open(os.path.join(d, "peritem.json"), "wb").write(pbytes)
        print(f"{name}: {rec['status']}: {rec['reason']}")
        return 0
    if cmd == "write" and len(argv) == 4:
        counts, conflicts = write(argv[2], argv[3])
        print(json.dumps(counts))
        for c in conflicts:
            print("conflict: " + c)
        return 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

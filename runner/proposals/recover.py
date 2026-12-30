"""Recover per-item scores for proposals scored before K125 (queue P44), by replaying their scoring at the commit of
their original propose run and accepting the replay only when its outputs are the original run's, round by round.

    python3 -I recover.py plan PROPOSALS_DIR TASK MAX OUT_JSON      which proposals to try, stratified, capped
    python3 -I recover.py verify PROPOSALS_DIR NAME REPLAY_DIR META_JSON OUT_DIR [DEV_KEY]   compare one replay
                                                                     with its original (and each score with the key)
    python3 -I recover.py write PROPOSALS_DIR STAGED_DIR [PLAN_JSON RUN]   add verified files beside the originals,
                                                                     and log every outcome

PROPOSALS_DIR is a checkout of the proposals branch (its proposals/ folder). REPLAY_DIR is one proposal's folder as the
score job of .github/workflows/propose.yml leaves it, run at the original commit (result.json, dev.json, records/).
META_JSON is the record job's own provenance, never the replay's: the run that made the replies and that run's head
(the original scoring commit, unless the proposal was rescored later from another commit: then the replay mismatches
rather than falsely verifies), both from the plan, this run and this script's commit. What the replay reports of
itself (REPLAY_DIR/meta.json: software versions, CPU and wall time) is kept as replay_reported. DEV_KEY is the task's
dev.key, built in the record job; it counts only when its sha256 is the one main's task card pins.

Acceptance (GPT, Forge Mail #270; pilot 2026-12-26, 17 of 20 optdigits): never the mean alone (two pilot proposals
share a mean of 0.9529 and differ on 52 items). A replay is "verified" only when the original run kept the proposal's
own record on the scored items (<name>-n<N>, N = the per-item count), no folder holds two records of one candidate and
size, every one of the proposal's own records has at least one round with an output hash and its input digests, and,
for every record of the proposal's own the original run kept, the replay has the same record with equal per-round output
hashes (reps[].stdout_sha256) and equal input and weights digests, and its valid, mean, se and ir_per_item are equal.
The baselines' records (majority, label-linear, references), retrained in the replay, are compared and reported in
other_records but do not decide: they don't bear on the proposal's own scores (2026-12-30 text batch). The compiled infer binary's hash is not compared:
it depends on the compiler build, while its outputs do not. A proposal with no original records cannot be verified and
is never written ("unverified"); a mismatch is recorded with its reason and nothing is written for it either.

write never overwrites: a proposal that already has peritem.json is left alone (an identical recovery is a no-op, a
different one a conflict), and the original result.json, dev.txt and records are never touched. Each written
peritem.json gets a recovery.json beside it with the provenance and digests, which store/build.py checks before it
ingests the scores."""
import base64
import hashlib
import json
import os
import sys

STATUSES = ("verified", "unverified", "mismatch", "failed")
SUMMARY = ("valid", "mean", "se", "ir_per_item")


def sha(b):
    return hashlib.sha256(b).hexdigest()


MAX_BYTES = 20_000_000   # no file a replay leaves is read past this (the replay job keeps its named files under it)
MAX_RECORDS = 1000        # counter records in one folder (a real run keeps 6 or so)


def load(p, limit=MAX_BYTES):
    with open(p, "rb") as f:
        b = f.read(limit + 1)
    if len(b) > limit:
        raise ValueError(f"a file is over {limit} bytes")   # no file name: a replay's names never reach a reason
    return json.loads(b)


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
    """-> ({key: digests}, [keys seen twice]). Two files with one key (two runs' records in one folder) are reported,
    never silently merged: either could be the one that matched."""
    d = os.path.join(folder, "records")
    out, dup = {}, []
    if os.path.isdir(d):
        names = sorted(f for f in os.listdir(d) if f.endswith(".json"))
        if len(names) > MAX_RECORDS:
            raise ValueError(f"{len(names)} counter records, over {MAX_RECORDS}")
        for f in names:
            k = _record_key(f)
            if k in out:
                dup.append(k)
            out[k] = record_digests(load(os.path.join(d, f), 1_000_000))
    return out, dup


def original_files(orig):
    """The exact files the check read from the original: sha256 of result.json and of every file under records/
    (by its path below records/, as store/build.py names it). recovery.json carries them, and the write (on a fresh
    checkout) and the store (at admission) recompute them: an original rescored or changed after the check never gets
    the old replay's scores (GPT #298). Reads are bounded; a link is refused."""
    def one(p, limit):
        if os.path.islink(p):
            raise ValueError("a link in the original")
        with open(p, "rb") as f:
            b = f.read(limit + 1)
        if len(b) > limit:
            raise ValueError(f"a file is over {limit} bytes")
        return sha(b)
    out = {"result.json": one(os.path.join(orig, "result.json"), MAX_BYTES), "records": {}}
    d = os.path.join(orig, "records")
    if os.path.islink(d):
        raise ValueError("a link in the original")
    if os.path.isdir(d):
        for root, dirs, files in os.walk(d):
            if any(os.path.islink(os.path.join(root, x)) for x in dirs):
                raise ValueError("a link in the original")
            for f in files:
                if len(out["records"]) >= MAX_RECORDS:
                    raise ValueError(f"over {MAX_RECORDS} files in records/")
                p = os.path.join(root, f)
                out["records"][os.path.relpath(p, d).replace(os.sep, "/")] = one(p, 2_000_000)
    return out


def _hex64(h):
    return isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h)


def _complete(dg):
    """A record that can vouch for a run: at least one round, every round with an output hash, and the digests of
    the inputs that matter by name, the weights and the input records (GPT #283: any non-empty map was accepted)."""
    return (bool(dg["outputs"]) and all(map(_hex64, dg["outputs"]))
            and all(_hex64(dg["inputs"].get(k)) for k in ("weights.bin", "in.rec"))
            and all(map(_hex64, dg["inputs"].values())))


def _here(mod):
    d = os.path.dirname(os.path.abspath(__file__))
    for p in (d, os.path.join(d, "..")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return __import__(mod)


def _peritem_mean(p):
    scores, _ = _here("peritem").unpack(p)
    return sum(scores) / len(scores) if scores else None


SOFTWARE = ("os", "gcc", "bwrap", "valgrind", "python", "numpy", "replay_wall_s", "replay_cpu_s")


def _reported(path):
    """What the replay says of itself (untrusted): only the known software fields, each a short string, a number or
    None; anything else is dropped. Never raises."""
    try:
        m = load(path)
        sw = m.get("software") if isinstance(m, dict) else None
        if not isinstance(sw, dict):
            return None
        out = {}
        for k in SOFTWARE:
            v = sw.get(k)
            if isinstance(v, str):
                out[k] = v[:200]
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) < 1e12:
                out[k] = v
            else:
                out[k] = None
        return {"software": out}
    except (OSError, ValueError, RecursionError):
        return None


def _scalar(v):
    """A replay-side value as kept in a record: a short string, a finite number, a bool or None; anything else (a list,
    a dict, something too deep to write back) is a placeholder, so a record can always be written."""
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v[:200]
    if isinstance(v, (int, float)) and v == v and abs(v) < 1e300:
        return v
    return f"<{type(v).__name__}>"


def card_pin(task):
    """The dev.key digest main's task card pins (tasks/<task>/card.json), or None: the trusted anchor for the key."""
    try:
        c = load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tasks", task, "card.json"))
        return (c.get("data") or {}).get("dev.key")
    except (OSError, ValueError, TypeError):
        return None


def verify(orig, replay, name, meta, key=None, pin=None):
    """-> (recovery record, peritem bytes or None). orig and replay are folders; nothing is written here.

    Everything in replay is untrusted (the replay job ran generated code). meta is the record job's own: the original
    run and its head from the plan, this run and this script's commit; what the replay says of itself (its meta.json)
    is kept apart as replay_reported. The stored bytes are built here from verified values only: scores computed from
    the outputs and the key, the outputs re-packed from the decoded stream, the summary from the original result.json,
    the run id of the original run. Verified needs: the decoded output stream hashes to the original run's own record
    on every round, every record of the proposal's own with its weights and input digests comes back equal, task, split and N
    agree, and every score is int(output record == key record) for a key whose sha256 is pin, the digest main's task
    card pins (GPT #283 and #286; separate agent's check of f695bf7)."""
    rec = {"name": name, "status": "failed", "reason": "",
           **{k: meta.get(k) for k in ("original_run", "replies_run_head", "replay_commit", "replay_run", "recover_commit")}}
    try:
        rec["replay_reported"] = _reported(os.path.join(replay, "meta.json"))
        o = load(os.path.join(orig, "result.json"))
        task = o.get("task")
        rec["task"] = task
        res = os.path.join(replay, "result.json")
        if not os.path.exists(res):
            rec["reason"] = "the replay left no result.json"; return rec, None
        n = load(res)
        rec["original"] = {k: o.get(k) for k in SUMMARY}
        rec["replayed"] = {k: _scalar(n.get(k)) for k in SUMMARY}
        dev_path = os.path.join(replay, "dev.json")
        if not os.path.exists(dev_path):
            rec["reason"] = "the replay left no dev.json"; return rec, None
        dj = load(dev_path)
        rec["split"] = _scalar(dj.get("split"))
        named = [d.get("sha256") for d in dj.get("digests") or []
                 if isinstance(d, dict) and d.get("name") == f"built/{task}/dev.key"]
        rec["dataset"] = {f"built/{task}/dev.key": named[0] if len(named) == 1 and _hex64(named[0]) else None}
        c = (dj.get("candidates") or {}).get(name)
        if not isinstance(c, dict) or not isinstance(c.get("items"), list) or not c["items"]:
            rec["reason"] = "the replay produced no per-item scores"; return rec, None
        N = len(c["items"])
        if dj.get("task") != task or dj.get("split") != "dev":
            rec["status"], rec["reason"] = "mismatch", "per-item scores for another task or split"; return rec, None
        if dj.get("n") != N:
            rec["status"], rec["reason"] = "mismatch", "per-item scores of another size than the run"; return rec, None
        if any(type(rec["original"][k]) is not type(n.get(k)) or rec["original"][k] != n.get(k) for k in SUMMARY):
            rec["status"], rec["reason"] = "mismatch", "valid, mean, se or ir_per_item differ"; return rec, None
        (od, odup), (nd, ndup) = records_in(orig), records_in(replay)
        # the replay's side only as far as it equals the original's: anything else is untrusted and stays out
        rec["rounds"] = {k: {"original": v, "replayed": v if nd.get(k) == v else ("missing" if k not in nd else "differs")}
                         for k, v in od.items()}
        own = f"{name}-n{N}"   # the proposal's own record on the scored items: the one that must come back
        if not od:
            rec["status"], rec["reason"] = "unverified", "the original run kept no counter records to compare"
            return rec, None
        if own not in od:
            rec["status"], rec["reason"] = "unverified", f"the original run kept no record of {own}"
            return rec, None
        if odup or ndup:
            rec["status"] = "mismatch"   # replay names stay out of the reason
            rec["reason"] = "; ".join(x for x in (odup and f"more than one record for {sorted(set(odup))} in the original",
                                                  ndup and f"{len(ndup)} records repeated in the replay") if x)
            return rec, None
        # the proposal's own records decide (2026-12-30, text batch: 41 of 44 refusals were only the label-linear
        # baseline, retrained in the replay, coming out differently; the proposal's own outputs and weights were equal).
        # The baselines' records are compared and reported, but they don't bear on the proposal's own scores
        mine = [k for k in od if k.startswith(f"{name}-n")]
        incomplete = [k for k in mine if not _complete(od[k]) or (k in nd and not _complete(nd[k]))]
        missing = [k for k in mine if k not in nd]
        differ = [k for k in mine if k in nd and od[k] != nd[k]]
        if incomplete or missing or differ:
            rec["status"] = "mismatch"
            rec["reason"] = (f"the proposal's records without every round's output hash or the weights and input digests "
                             f"{incomplete}, missing from the replay {missing}, or with other outputs or inputs {differ}")
            return rec, None
        others = [k for k in od if k not in mine]
        rec["other_records"] = {"equal": [k for k in others if nd.get(k) == od[k]],
                                "differ": [k for k in others if k in nd and nd[k] != od[k]],
                                "missing": [k for k in others if k not in nd]}
        # the scored outputs are the ones the original run hashed, on every round
        try:
            stream = base64.b64decode(c.get("output_b64") or "", validate=True)
        except ValueError:   # binascii.Error: the non-validating decoder would read junk as the same stream
            rec["status"], rec["reason"] = "mismatch", "the scored outputs are not plain base64"; return rec, None
        rec["output_stream_sha256"] = sha(stream)
        if set(od[own]["outputs"]) != {sha(stream)}:
            rec["status"], rec["reason"] = "mismatch", "the scored outputs are not the ones the original run hashed"
            return rec, None
        recs = _here("records").unpack(stream)
        if len(recs) != N:
            rec["status"], rec["reason"] = "mismatch", "the output stream has another item count"; return rec, None
        if key is None or pin is None:
            rec["status"], rec["reason"] = "unverified", "no pinned dev.key to check each score against its output"
            return rec, None
        kb = open(key, "rb").read()
        if sha(kb) != pin:
            rec["status"], rec["reason"] = "mismatch", "the dev.key here is not the one the task card pins"
            return rec, None
        if rec["dataset"].get(f"built/{task}/dev.key") != pin:
            rec["status"], rec["reason"] = "mismatch", "the replay scored against another dev.key"; return rec, None
        keys = _here("records").unpack(kb)
        scores = [int(k == x) for k, x in zip(keys, recs)]
        if len(keys) != N or [it.get("score") if isinstance(it, dict) else None for it in c["items"]] != scores:
            rec["status"], rec["reason"] = "mismatch", "a score does not follow from its output and the key"
            return rec, None
        if sum(scores) / N != o.get("mean"):
            rec["status"], rec["reason"] = "mismatch", "per-item scores do not average to the recorded mean"; return rec, None
        pi = dict({"task": task, "split": "dev", "run_id": str(meta.get("original_run") or ""), "candidate": name,
                   "mean": o.get("mean"), "se": o.get("se"), "ir_per_item": o.get("ir_per_item")},
                  **_here("peritem").pack(scores, base64.b64encode(stream).decode()))
        left = os.path.join(replay, "peritem.json")
        if os.path.exists(left):   # what the replay itself kept must say the same scores and outputs
            try:
                lp = load(left)
                same = (lp.get("task"), lp.get("split"), lp.get("n")) == (task, "dev", N) and \
                    [list(x) if x is not None else None for x in _here("peritem").unpack(lp)] == [scores, recs]
            except Exception:   # untrusted: anything it cannot be read as (a short score_bits raises IndexError)
                same = False
            if not same:
                rec["status"], rec["reason"] = "mismatch", "the replay's peritem.json says other scores or outputs"
                return rec, None
        pbytes = json.dumps(pi, separators=(",", ":")).encode()
        rec["bound"] = original_files(orig)
        rec["peritem"] = {"sha256": sha(pbytes), "n": N, "mean": sum(scores) / N, "task": task, "split": "dev"}
        rec["status"] = "verified"
        rec["reason"] = (f"{len(mine)} own counter records, every round's outputs equal; {N} scores checked against the pinned "
                         f"dev.key; baseline records equal {len(rec['other_records']['equal'])} of {len(others)}")
        return rec, pbytes
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        # the type only: an exception's message can carry a replay's file names or text
        rec["status"], rec["reason"] = "failed", f"a file could not be read or checked ({type(exc).__name__})"
        return rec, None
    finally:
        rec["reason"] = str(rec["reason"])[:300]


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
        own = [k for k in records_in(d)[0] if k.startswith(name + "-n") and k != name + "-n0"]
        (want if own else unverifiable).append(name)
    want.sort(key=lambda n: int(n.split("-")[1]))
    if cap and len(want) > cap:
        step = len(want) / cap
        want = [want[int(i * step)] for i in range(cap)]
    return {"task": task, "cap": cap, "replay": want, "unverifiable": unverifiable}


def write(proposals, staged, plan_file=None, run=""):
    """Copy each staged verified recovery beside its original, never over anything, and append every outcome
    (verified or not, and the plan's unverifiable and unreplayed proposals) to proposals/recovery-log.jsonl.
    -> (counts by outcome, conflicts)."""
    counts = {"written": 0, "already": 0, "conflict": 0, "not verified": 0}
    conflicts, log = [], []
    names = sorted(os.listdir(staged)) if os.path.isdir(staged) else []
    for name in names:
        s = os.path.join(staged, name)
        rp = os.path.join(s, "recovery.json")
        if not os.path.exists(rp):
            continue
        rec = load(rp)
        log.append({"name": name, "status": rec.get("status"), "reason": rec.get("reason")})
        if rec.get("status") != "verified" or not os.path.exists(os.path.join(s, "peritem.json")):
            counts["not verified"] += 1; continue
        pbytes = open(os.path.join(s, "peritem.json"), "rb").read()
        if sha(pbytes) != (rec.get("peritem") or {}).get("sha256"):
            counts["not verified"] += 1; log[-1].update(status="failed", reason="staged bytes are not the verified ones")
            continue
        d = os.path.join(proposals, "proposals", name)
        if not os.path.isdir(d):
            counts["conflict"] += 1; conflicts.append(f"{name}: no such proposal"); continue
        try:
            now = original_files(d)
        except (OSError, ValueError):
            now = None
        if not isinstance(rec.get("bound"), dict):
            counts["not verified"] += 1
            log[-1].update(status="failed", reason="no record of the original files checked; nothing written")
            continue
        if now != rec["bound"]:   # rescored or changed since the check: the replay is stale
            counts["conflict"] += 1; conflicts.append(f"{name}: the original changed after the check")
            log[-1].update(status="stale", reason="the original changed after the check; nothing written")
            continue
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
    if plan_file:
        plan = load(plan_file)
        seen = {e["name"] for e in log}
        log += [{"name": n, "status": "failed", "reason": "no replay came back (the job failed or timed out)"}
                for n in plan.get("replay", []) if n not in seen]
        log += [{"name": n, "status": "unverifiable", "reason": "the original run kept no record to compare"}
                for n in plan.get("unverifiable", [])]
    if log:
        with open(os.path.join(proposals, "proposals", "recovery-log.jsonl"), "a") as f:
            for e in log:
                f.write(json.dumps(dict(e, run=run), sort_keys=True) + "\n")
    return counts, conflicts


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "plan" and len(argv) == 6:
        out = plan(argv[2], argv[3], int(argv[4]))
        json.dump(out, open(argv[5], "w"), indent=1)
        print(f"replay {len(out['replay'])}, unverifiable {len(out['unverifiable'])}")
        return 0
    if cmd == "verify" and len(argv) in (7, 8):
        proposals, name, replay, meta, out = argv[2:7]
        orig = os.path.join(proposals, "proposals", name)
        try:
            pin = card_pin(load(os.path.join(orig, "result.json")).get("task") or "")
        except (OSError, ValueError, AttributeError):
            pin = None
        try:
            rec, pbytes = verify(orig, replay, name, load(meta), argv[7] if len(argv) == 8 else None, pin)
        except Exception as exc:   # whatever was missed still leaves a whole record, never "no replay came back"
            rec, pbytes = {"name": name, "status": "failed", "reason": f"verify crashed: {type(exc).__name__}"}, None
        try:
            text = json.dumps(rec, indent=1, sort_keys=True)
        except (RecursionError, ValueError, TypeError) as exc:   # never a half-written record
            rec, pbytes = {"name": name, "status": "failed", "reason": f"record not writable: {type(exc).__name__}"}, None
            text = json.dumps(rec, indent=1, sort_keys=True)
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        if pbytes is not None:
            open(os.path.join(d, "peritem.json.tmp"), "wb").write(pbytes)
            os.replace(os.path.join(d, "peritem.json.tmp"), os.path.join(d, "peritem.json"))
        open(os.path.join(d, "recovery.json.tmp"), "w").write(text)
        os.replace(os.path.join(d, "recovery.json.tmp"), os.path.join(d, "recovery.json"))
        print(f"{name}: {rec['status']}: {rec['reason']}")
        return 0
    if cmd == "write" and len(argv) in (4, 6):
        counts, conflicts = write(argv[2], argv[3], *(argv[4:6] or [None, ""]))
        print(json.dumps(counts))
        for c in conflicts:
            print("conflict: " + c)
        return 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

"""Daily digest: the automatic handoff (queue P8). Facts by script; a short summary by a free model, checked by script.

python3 worker/digest.py facts MAIN_WT QUEUE_WT RUNS_WT OUT_DIR [--hours 24]   # no keys
python3 worker/digest.py summary OUT_DIR                                         # key: one free-model call
python3 worker/digest.py write RUNS_WT OUT_DIR                                   # no keys: commits digest/DATE.md

The facts section is the record: queue items that changed status, worker runs with their results, commits on main,
budget used per pool, and the open list in the queue's own order. The summary is labelled as model-drafted; any
sentence in it with a number but no evidence pointer (a path, run ID, commit or item ID) is flagged, as P8 asks.
"""
import datetime as dt, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import queue_ops as Q  # noqa: E402

SUMMARY_MODEL = ("cloudflare", "@cf/openai/gpt-oss-120b")
POINTER = re.compile(r"(\b[QP]\d+\b|\brun \d{6,}|\b\d{8,}\b|\b[0-9a-f]{7,40}\b|[\w./-]+/[\w.-]+|\w+\.(md|py|json|c|yml)\b)")


def git(wt, *a):
    return subprocess.run(["git", "-C", wt, *a], capture_output=True, text=True).stdout


def queue_at(wt, since):
    """(queue, label): the queue at the last commit before `since`; if the queue file didn't exist then, its oldest
    version inside the window (digest 2026-11-18: the queue was younger than the window, so every item read as new)."""
    sha = git(wt, "rev-list", "-1", f"--before={since}", "HEAD").strip()
    s = git(wt, "show", f"{sha}:{Q.QUEUE}") if sha else ""
    if s:
        return json.loads(s), "the window's start"
    for sha in git(wt, "rev-list", "--reverse", f"--since={since}", "HEAD", "--", Q.QUEUE).split():
        s = git(wt, "show", f"{sha}:{Q.QUEUE}")
        if s:
            return json.loads(s), f"its first version in the window ({sha[:7]})"
    return None, "none found"


def facts(main_wt, queue_wt, runs_wt, out, hours=24):
    t = Q.now()
    since = Q.iso(t - dt.timedelta(hours=hours))
    q = Q.load(queue_wt)
    old, base = queue_at(queue_wt, since)
    old_status = {i["id"]: i.get("status") for i in (old or {}).get("items", [])}
    changed = [(i["id"], old_status.get(i["id"], "new"), i.get("status"), i["title"][:110]) for i in q["items"]
               if old_status.get(i["id"], "new") != i.get("status")]
    runs = [(i["id"], r) for i in q["items"] for r in i.get("runs", []) if r.get("at", "") >= since]
    commits = git(main_wt, "log", f"--since={since}", "--format=%h %s").strip().splitlines()
    ledgers = {}
    day = (t - dt.timedelta(hours=hours)).date()
    while day <= t.date():
        d = day.strftime("%Y-%m-%d")
        p = os.path.join(runs_wt, "ledger", d + ".json")
        if os.path.exists(p):
            ledgers[d] = {k: {x: v.get(x, 0) for x in ("reserved", "calls", "tokens", "neurons", "usd")} for k, v in json.load(open(p)).items()}
        day += dt.timedelta(days=1)
    by = {i["id"]: i for i in q["items"]}
    open_list = [i for i in q["items"] if i.get("status") in ("open", "in progress")]
    lines = [f"# Digest {t.strftime('%Y-%m-%d')} (facts by script, {hours} h to {Q.iso(t)})", "",
             f"## Queue: status changes ({len(changed)}, compared with {base})"]
    lines += [f"- {a}: {b} -> {c}. {d}" for a, b, c, d in changed] or ["- none"]
    merges = owner_merges(q)
    share = owner_share(q, since)
    lines = lines[:2] + [f"## Waiting on your merge ({len(merges)}: tested and approved code on paths only a person merges; [card] = a research card from text anyone can write)"] + (
        merges or ["- none"]) + [f"- Owner-merge share of new code items: {share[0]}/{share[1]}"] + [""] + lines[2:]
    lines += ["", f"## Worker runs ({len(runs)})"]
    lines += [f"- {a}: {r.get('result')} by {r.get('worker') or 'a chat'} at {r.get('at')}; {r.get('where', '')} {('(lease lost)' if r.get('lost_lease') else '')}".rstrip()
              for a, r in runs] or ["- none"]
    lines += ["", f"## Commits on main ({len(commits)})"] + ([f"- {c}" for c in commits] or ["- none"])
    lines += ["", "## Budget used (ledger on worker-runs)"]
    lines += [f"- {d} {k}: {v}" for d, l in ledgers.items() for k, v in l.items()] or ["- no worker spend recorded"]
    lines += ["", f"## Models asked at least {SILENT_MIN} times that never answered"] + (silent_models(os.path.join(runs_wt, "ledger", "calls.jsonl"), since) or ["- none"])
    lines += ["", "## Open list, in the queue's order (first 12)"]
    for i in open_list[:12]:
        waits = [b for b in i.get("blocked_by", []) if by.get(b, {}).get("status") != "done"]
        lines.append(f"- {i['id']} [{i.get('status')}{', claimed by ' + i['claimed_by'] if i.get('claimed_by') else ''}"
                     f"{', waits on ' + ', '.join(waits) if waits else ''}{', worker-ready' if i.get('targets') and not waits else ''}]: {i['title'][:120]}")
    lines += ["", "## Worker measures (queue P9: measured by script every day)"] + metrics(queue_wt, since, q)
    lines += ["", "## Loop measures (owner 2026-11-20: is it getting faster, and who still has to step in?)"] + loop_metrics(q, since, ledgers)
    dpath = os.path.join(out, "diagnose.json")
    if os.path.exists(dpath):
        import diagnose
        lines += ["", "## Failed runs by class (worker/diagnose.py; what the system does with each)"] + diagnose.report(json.load(open(dpath)))
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "facts.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    return 0


SILENT_MIN = 5


def silent_models(path, since):
    """Models that were called and gave no reply at all in the window, most calls first. By script, from the call ledger. 2026-12-23: NVIDIA
    dropped Nemotron 3 Ultra; 400 calls met a 404 in three days while it stood as a coder, a reader and a checker."""
    rows = {}
    try:
        lines = open(path, encoding="utf-8", errors="replace").readlines()   # one broken byte must not cost the whole digest
    except OSError:
        return ["- not measured: no call ledger"]
    for l in lines:
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if isinstance(r, dict) and str(r.get("t") or "") >= since:
            n = rows.setdefault((str(r.get("engine")), str(r.get("model"))), {"n": 0, "ok": 0, "why": {}, "slots": set()})
            n["n"] += 1
            n["ok"] += r.get("status") == 200
            n["why"][str(r.get("status"))] = n["why"].get(str(r.get("status")), 0) + 1
            n["slots"].add(str(r.get("slot") or r.get("run") or "?").split("-")[0])
    return [f"- {e} {m}: {v['n']} calls, no reply ({', '.join(f'{k}: {x}' for k, x in sorted(v['why'].items()))}); asked by {', '.join(sorted(v['slots']))}"
            for (e, m), v in sorted(rows.items(), key=lambda kv: -kv[1]["n"]) if v["n"] >= SILENT_MIN and not v["ok"]]


def owner_merges(q):
    """The owner's one daily list (S1-F017, 2026-12-12): approved, tested PRs on paths only a person may merge, each with
    the evidence the tier recorded. Items waiting on the owner whose last move is keyed-merge or guard-merge. Also a PR the
    worker left in review because only a person may merge it (a research card whose claims come from text anyone can write):
    no list named those until 2026-12-22, and R158's PR #540 had waited 7 days."""
    import pr_sync as PS, transitions as T
    out = []
    for i in q["items"]:
        r = (i.get("runs") or [{}])[-1]
        if i.get("status") == "waiting on the owner":
            cat = T.owner_only(r.get("result"))
            if cat in ("keyed-merge", "guard-merge"):
                pr = re.search(r"PR #(\d+)", str(r.get("result", "")))
                out.append(f"- {i['id']} [{cat}] PR #{pr.group(1) if pr else '?'}: {i['title'][:100]} | "
                           f"{str(r.get('result', ''))[len('owner-only: ' + cat + ': '):][:240]}")
        elif i.get("status") == "review" and not i.get("code") and PS.pr_number(i):
            out.append(f"- {i['id']} [card] PR #{PS.pr_number(i)}: {i['title'][:100]} | {'; '.join(map(str, r.get('why') or []))[:240]}")
    return out


def owner_share(q, since):
    """S1-03 / S1-F017: (owner, total) - of the code items filed since `since` (by filed_at or generated_at), how
    many name a file or test for which tier.merge_allowed is false (only a person may merge it). Total is every
    code item in the window, so owner/total is the share that lands on the owner's merge list."""
    import tier as T
    owner = total = 0
    for i in q["items"]:
        code = i.get("code") or {}
        if not code:
            continue
        t = i.get("filed_at") or i.get("generated_at") or ""
        if t < since:
            continue
        total += 1
        files = list(code.get("files") or []) + [code.get("test")]
        if any(f and not T.merge_allowed(f) for f in files):
            owner += 1
    return owner, total


def metrics(queue_wt, since, q):
    """From the queue branch's own history: claims, double claims (an item claimed while another worker holds it),
    releases, expired leases; and from the items' run notes: results by kind and job type."""
    subj = git(queue_wt, "log", "--reverse", f"--since={since}", "--format=%s").splitlines()
    holder, claims, double, releases, expired = {}, 0, [], 0, 0
    for s_ in subj:
        m = re.match(r"worker: (worker-\d+) claims (\S+)", s_)
        if m:
            claims += 1
            if holder.get(m.group(2)) not in (None, m.group(1)):
                double.append(f"{m.group(2)} by {m.group(1)} while {holder[m.group(2)]} held it")
            holder[m.group(2)] = m.group(1)
            for x in re.findall(r"'([^']+)'", s_.split("(leases expired", 1)[1] if "(leases expired" in s_ else ""):
                if x != m.group(2):
                    holder.pop(x, None)   # review N7: a claim commit can also expire other leases
            continue
        m = re.match(r"worker: (worker-\d+) (releases|records \(lease lost\)) (\S+)", s_)
        if m:
            releases += 1
            if holder.get(m.group(3)) == m.group(1):
                holder.pop(m.group(3))
            continue
        if s_.startswith("worker: leases expired"):
            expired += 1
            for x in re.findall(r"'([^']+)'", s_):   # an expired lease frees the item (review: no false double claims)
                holder.pop(x, None)
    results = {}
    for i in q["items"]:
        for r in i.get("runs", []):
            if r.get("at", "") >= since and r.get("outcome") != "claim":   # claims are counted from commits above (P37b)
                results[str(r.get("result"))] = results.get(str(r.get("result")), 0) + 1
    return [f"- claims {claims}, releases {releases}, double claims {len(double)}{': ' + '; '.join(double) if double else ''}, "
            f"lease-expiry commits {expired}",
            f"- results: {', '.join(f'{k} {v}' for k, v in sorted(results.items())) or 'none'}",
            "- spot-check acceptance (Claude or the owner): recorded per item when checked; not measured by script"]


def moves_and_expiries(runs, since):
    """(moves, lease expiries) from run records with `at` at or after `since` (K672).

    Record schema, copied from the run-record writer's keys as they are read back in this repository
    (digest.metrics and digest.loop_metrics, per P37b): each run is a dict with `at` (ISO-8601 `...Z`,
    compared as a string), `outcome` (a claim run is `"claim"`), and `lost_lease` (true when the lease was
    lost). A move is a run whose outcome is not `"claim"` and whose lease was not lost: a lease expiry is
    the lease ending, not an action the worker took, so it is counted only as an expiry.
    Note: runner/run.py and runner/records.py write only evaluation/checker records (length-prefixed bytes,
    no such keys); the queue-run record writer's keys are these, as verified against the readers.
    """
    moves = expiries = 0
    for r in runs:
        if str(r.get("at") or "") < since:
            continue
        if r.get("lost_lease"):
            expiries += 1
        elif r.get("outcome") != "claim":
            moves += 1
    return moves, expiries


LANDED = {"merged", "confirm", "solved", "decide_done"}
PAID_POOLS = ("openrouter_paid", "anthropic")


def actor(w):
    w = str(w or "")
    return ("free worker" if w.startswith("worker-") else "Claude API tier" if w.startswith("tier-")
            else "generator" if w.startswith("generator") else "experiment job" if w.startswith("experiment")
            else "drain script" if w.startswith("drain-script") else "PR sync" if w.startswith("pr-sync")
            else "Claude session" if w.startswith("claude") else "owner or chat")


# Actors that run with no person present (P9: the share of work done with no human). "Claude session" is left out: it
# covers both scheduled shifts and chats with the owner (worker names claude-shift, chat-claude-...), so it cannot be
# counted either way; "experiment" runs were labelled "owner or chat" before 2026-12-03.
NO_HUMAN = ("free worker", "Claude API tier", "generator", "experiment job", "drain script", "PR sync")


def no_human_count(actors):
    """(how many of these actor labels ran with no person present, how many labels)."""
    actors = list(actors)
    return sum(a in NO_HUMAN for a in actors), len(actors)


def no_human_trend(weeks):
    """K505: per-week no-human share, oldest week first; each week is a list of actor labels as no_human_count takes."""
    out = []
    for ix, labels in enumerate(weeks):
        n, t = no_human_count(labels)
        out.append({"week": ix, "no_human": n, "total": t, "share": n / t if t else None})
    return out


def idle_runs(since):
    """Worker runs in the window that claimed nothing although not stopped for budget (needs GH_TOKEN; else None)."""
    if not os.environ.get("GH_TOKEN"):
        return None
    repo = os.environ.get("GITHUB_REPOSITORY", "5kasgard/exagium")
    ids = subprocess.run(["gh", "api", f"repos/{repo}/actions/workflows/worker.yml/runs?per_page=100&created=>={since[:10]}",
                          "-q", f'.workflow_runs[] | select(.created_at >= "{since}") | .id'], capture_output=True, text=True).stdout.split()
    n = 0
    for rid in ids:
        jobs = subprocess.run(["gh", "api", f"repos/{repo}/actions/runs/{rid}/jobs", "-q",
                               '[.jobs[] | select(.name=="land" or .name=="idle") | "\(.name)=\(.conclusion)"] | join(",")'],
                              capture_output=True, text=True).stdout
        n += "land=skipped" in jobs and "idle=" in jobs and "idle=skipped" not in jobs
    return n, len(ids)


def retry_yield(q, since, told=None):
    """(retries, reached a PR, refused for the same reason again): code attempts since `since` on an item whose last attempt was
    refused, by its own run or as a PR by the tier. A retry is only worth its run if it does something the last one did not
    (2026-12-22: 164 of 210 retries had been told nothing; code_job.earlier now shows every one the reasons). "Same reason"
    compares the failing test files, or else the first words: before that day a failed test was recorded as "x.py rc 1".
    told: only the retries of items that an earlier run had judged and refused (True), or only the others (False: no model answer, a
    run that died). Telling reasons can only help the first (GPT's review, 2026-12-23). A bare "no edits" of the time before kinds
    were recorded is a refusal whose reason was lost: that is how a draft the script check refused was written down."""
    import code_job as CJ
    sig = lambda r: re.sub(r"\d+", "N", re.sub(r"(\.py rc \d+)[^;]*", r"\1", CJ.refusal(r) or ""))[:80]
    judged = lambda r: bool(CJ.refusal(r)) or "kind" not in r and "no edits" in (r.get("why") or [])
    n = pr = same = 0
    for i in q["items"]:
        prev, known = None, False
        for r in (i.get("runs") or []) if i.get("code") else []:
            if str(r.get("worker") or "").startswith("tier-") and r.get("outcome") == "redo" and "not merged: " in str(r.get("result")):
                prev = r if CJ.refusal(r) else None   # approved but no longer fitting main: the next attempt is a first one again
            if str(r.get("worker") or "").startswith("worker-") and r.get("outcome") in ("failed", "guard_blocked", "pr", "merged"):
                if prev is not None and str(r.get("at") or "") >= since and told in (None, known):
                    n += 1
                    pr += r["outcome"] in ("pr", "merged")
                    same += r["outcome"] not in ("pr", "merged") and bool(sig(r)) and sig(r) == sig(prev)
                prev = r if r["outcome"] in ("failed", "guard_blocked") else None
            known = known or judged(r)
    return n, pr, same


def loop_metrics(q, since, ledgers):
    """Throughput, who acted, outcome classes, spend and cost per landed item, idle runs with budget left. By script."""
    acts, outcomes, landed, landed_by = {}, {}, 0, []
    for i in q["items"]:
        for r in i.get("runs", []):
            if r.get("at", "") >= since and r.get("outcome") != "claim":   # a claim is not an action taken (P37b)
                a = actor(r.get("worker"))
                acts[a] = acts.get(a, 0) + 1
                o = r.get("outcome") or "none"
                outcomes[o] = outcomes.get(o, 0) + 1
                landed += o in LANDED
                if o in LANDED:
                    landed_by.append(a)
    usd = sum(float((v or {}).get("usd", 0) or 0) for l in ledgers.values() for k, v in l.items() if k in PAID_POOLS)
    calls = {}
    for l in ledgers.values():
        for k, v in l.items():
            calls[k] = calls.get(k, 0) + int((v or {}).get("calls", 0) or 0)
    idle = idle_runs(since)
    fortnight = (dt.datetime.fromisoformat(since.replace("Z", "+00:00")) - dt.timedelta(days=13)).strftime("%Y-%m-%dT%H:%M:%SZ")
    n, pr, same = retry_yield(q, fortnight)
    share = lambda t: f"{t[0]}" + (f", {t[1] / t[0]:.2f}, {t[2] / t[0]:.2f}" if t[0] else "")
    return [f"- items landed (merged, confirmed, solved or decided done): {landed}",
            f"- moves by actor: {', '.join(f'{k} {v}' for k, v in sorted(acts.items())) or 'none'}",
            f"- outcomes: {', '.join(f'{k} {v}' for k, v in sorted(outcomes.items())) or 'none'}",
            f"- paid spend: ${usd:.4f}" + (f" (${usd / landed:.4f} per landed item)" if landed else "")
            + f"; calls by pool: {', '.join(f'{k} {v}' for k, v in sorted(calls.items())) or 'none'}",
            f"- worker runs that found no ready item with budget left: " + (f"{idle[0]} of {idle[1]}" if idle else "not measured (no GH_TOKEN)"),
            "- landed with no person present (P9): " + (lambda n, t: f"{n} of {t} ({n / t:.2f})" if t else "none landed")(*no_human_count(landed_by)),
            f"- worker runs in which no provider answered: {outcomes.get('outage', 0)}" + (" (the items wait, nothing is held against them; see router/slots.py for who is asked)" if outcomes.get("outage") else ""),
            f"- code retries after a refused attempt, 14 days: {n}" + (f", reached a PR {pr} ({pr / n:.2f}), refused for the same reason "
            f"again {same} ({same / n:.2f}); before retries were told the reason, 14 days to 2026-12-22: 205, 0.28, 0.19" if n else ""),
            f"  - of these, after a refusal that judged the change: {share(retry_yield(q, fortnight, True))} (before: 196, 0.29, 0.19); "
            f"after nothing but calls without an answer or runs that died: {share(retry_yield(q, fortnight, False))} (before: 9, 0.11, 0.00)"]


def cost_per_accepted(rows):
    """K490: per pool, the total usd, the count of accepted rows, and usd per accepted item (None when none was accepted).
    Takes plain rows {'pool', 'usd', 'accepted'}; reads no file and makes no call. Sorted by pool name."""
    acc = {}
    for r in rows:
        p = acc.setdefault(r["pool"], {"usd": 0.0, "accepted": 0})
        p["usd"] += float(r["usd"])
        p["accepted"] += 1 if r["accepted"] else 0
    out = {}
    for pool in sorted(acc):
        a = acc[pool]
        a["per_accepted"] = a["usd"] / a["accepted"] if a["accepted"] else None
        out[pool] = a
    return out


def claude_tokens_per_landed(rows, pool_key, pool, token_keys, landed_key):
    """K618: per pool, tokens summed over the pool's landed rows divided by the count of those rows
    (None when the pool has no landed row). Takes plain rows; the caller passes every key name and the
    pool label, so no field name or label is guessed. Reads no file and makes no call."""
    landed = [r for r in rows if r.get(pool_key) == pool and r.get(landed_key)]
    if not landed:
        return None
    return float(sum(sum(r[k] for k in token_keys) for r in landed) / len(landed))


def flag(summary):
    out = []
    for s in re.split(r"(?<=[.!?])\s+", summary or ""):
        if re.search(r"\d", s) and not POINTER.search(s):
            out.append(s.strip())
    return out


def summary(out):
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "router"))
    import engines
    f = open(os.path.join(out, "facts.md")).read()
    prompt = ("Write a short handoff (at most 8 sentences) from these facts only: what changed, what is blocked or stuck, "
              "and what the next three items are. Cite the item ID, run ID, commit or file for every number. Add nothing "
              "the facts don't say.\n\n" + f)
    r = engines.call(*SUMMARY_MODEL, prompt, max_tokens=3000)
    json.dump({k: r.get(k) for k in ("t", "engine", "model", "ok", "status", "latency_s", "usage", "error", "text")},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    with open(os.path.join(out, "calls.jsonl"), "w") as fh:
        fh.write(json.dumps({k: r.get(k) for k in ("t", "engine", "model", "ok", "status", "latency_s", "usage")}) + "\n")
    print("summary ok", r["ok"], r["status"])
    return 0


def write(runs_wt, out):
    f = open(os.path.join(out, "facts.md")).read()
    s = {}
    if os.path.exists(os.path.join(out, "summary.json")):
        s = json.load(open(os.path.join(out, "summary.json")))
    text = (s.get("text") or "").strip()
    flagged = flag(text)
    body = f + "\n## Summary (drafted by " + (s.get("model") or "no model") + "; not checked by a person)\n\n" + \
        (text or "_no summary: " + str(s.get("error") or "the summary job did not run") + "_") + "\n"
    if flagged:
        body += "\n**Flagged: a number with no evidence pointer:**\n" + "\n".join(f"- {x}" for x in flagged) + "\n"
    day = Q.now().strftime("%Y-%m-%d")
    for _ in range(Q.TRIES):
        subprocess.run(["git", "-C", runs_wt, "fetch", "-q", "--depth", "5", "origin", "worker-runs"], capture_output=True)
        subprocess.run(["git", "-C", runs_wt, "reset", "-q", "--hard", "FETCH_HEAD"], capture_output=True)
        p = os.path.join(runs_wt, "digest", day + ".md")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write(body)
        subprocess.run(["git", "-C", runs_wt, "add", p], check=True)
        subprocess.run(["git", "-C", runs_wt, "-c", "user.name=exagium-worker", "-c", "user.email=worker@exagium.invalid",
                        "commit", "-qm", f"digest {day}"], check=True)
        if subprocess.run(["git", "-C", runs_wt, "push", "-q", "origin", "HEAD:worker-runs"]).returncode == 0:
            print(f"digest/{day}.md written; {len(flagged)} sentence(s) flagged")
            return 0
    return 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "facts":
        h = int(a[a.index("--hours") + 1]) if "--hours" in a else 24
        sys.exit(facts(a[1], a[2], a[3], a[4], h))
    sys.exit({"summary": lambda: summary(a[1]), "write": lambda: write(a[1], a[2])}[a[0]]())

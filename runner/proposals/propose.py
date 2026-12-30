"""Ask a free model for new candidates (queue P5). Holds the key; runs no generated code.
python3 -I runner/proposals/propose.py OUT_DIR N START [--dry] [--arm baseline|packet] [--packet PATH]
--arm packet (queue P5d, K85) adds the parent run's telemetry packet (packet.build's JSON) to the prompt and allows one repair
call through repair.run_arm when extract refuses the reply; baseline (default) is one call, as before. Both write <k>/calls, <k>/arm.
--history DIR (2026-12-22) holds HISTORY-<task>.md, what earlier proposals found (history.py): a coin per proposal, fixed by the run
id, shows it (arm "history") or withholds it (arm "control"); experiments/proposer_history.py compares the two.
Writes OUT_DIR/<k>/{task, shown, prompt.md, reply.md, finish} for k in 0..N-1 (task k is the k-th of --tasks a,b,c when given, from
runner/proposals/arms.py's decision; else TASKS[(START + k) % 3]) and appends one line
per call to OUT_DIR/calls.jsonl (for worker/ledger.py record). One call per proposal, no retry (PLAN.md), unless a model gives no
answer: then the next of MODELS is asked. <k>/model names the one asked last, so the one that wrote the reply.
--dry makes no call: the reply is the example candidate itself, a known-good answer, so the score and record path can be
tested end to end before real calls are spent (2026-11-19: a shell bug lost the first real run's scoring)."""
import glob, hashlib, json, os, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "router"))
sys.path.insert(0, HERE)   # extract, repair (python3 -I leaves the script folder off sys.path)
import engines  # noqa: E402
import extract  # noqa: E402
import repair  # noqa: E402
import time  # noqa: E402

ENGINE, MODEL, MAX_TOKENS = "nvidia", "nvidia/nemotron-3-ultra-550b-a55b", 16000
# Asked when MODEL gives no answer, on the same free host and key (PLAN.md, amendment 2026-12-24; kept by its verdict of 12-25). It always
# reasons, and at full effort unless told otherwise (docs.nvidia.com, GLM-5.3-Flash); at that it used up its tokens before answering code jobs
SECOND, SECOND_ARGS = "z-ai/glm-5.3-flash", {"effort": "low"}
# Asked when neither answers (owner 2026-12-25: "good to have both"; PLAN.md amendment 2026-12-25): another host, so it does not go down
# with NVIDIA. At full effort it spent all 16,000 tokens on reasoning (run 51481131551), hence "low"
THIRD_ENGINE, THIRD, THIRD_ARGS = "openrouter", "nvidia/nemotron-3.5-super-vl:free", {"effort": "low"}
MODELS = (MODEL, SECOND, THIRD)   # the order they are first asked in
HOST = {MODEL: ENGINE, SECOND: ENGINE, THIRD: THIRD_ENGINE}
ARGS = {SECOND: SECOND_ARGS, THIRD: THIRD_ARGS}
# the trial's rule as it stood when a slot was assigned (experiments/proposer_history.py, runner/proposals/PLAN.md)
POLICY = "history-trial 2026-12-25"
TASKS = ("optdigits", "text", "adult")
EXAMPLE = "label-linear"
PILOT_DIR = os.path.join(ROOT, "runner", "results", "packet-pilot")   # experiments/packet_pilot.py's RESULTS_DIR


def section(md, title):
    s = md.split("## " + title, 1)[1]
    return "## " + title + s.split("\n## ", 1)[0]


def families():
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runner", "candidates", "*"))):
        name = os.path.basename(d)
        if name.startswith(("sat-", "online-", "proof-", "lean-")):   # online-*: feedback-mode candidates (runner/CONTRACT.md, K99);
            continue                                # their infer reads interleaved keys; proof-*, lean-*: proof tasks (K123, P34). Neither
                                                    # is an example for a label task
        if not os.path.isfile(os.path.join(d, "train.py")):
            # a folder made ready for a worker before its candidate exists (online-logreg, PR #271 for K99) is not yet
            # a family: on 2026-12-01 from 11:30Z this crashed propose.yml and runner/proposals/test_proposals.py, and
            # every code item whose checks ran that file failed with "no accepted edit" (K95, K102, K103)
            continue
        parts = open(os.path.join(d, "train.py")).read().split('"""')
        # a model-written candidate admitted as is may have no docstring (label-mlp2l, P5a): 26 propose runs crashed
        # here on 2026-11-19 22:43-23:07Z, each holding 3 reserved calls
        doc = parts[1].strip().split("\n")[0] if len(parts) > 2 else "(no description in train.py)"
        out.append(f"- {name}: {doc}")
    return "\n".join(out)


def scores(task):
    """The latest committed dev lines for the task (P3 step 1 if present, else P2)."""
    for p in sorted(glob.glob(os.path.join(ROOT, "runner", "results", "*", "ci", f"dev-{task}.txt")), reverse=True):
        return "\n".join(l for l in open(p).read().splitlines() if l.strip()[:1].isalpha() or l.startswith("  "))[:3000]
    return "(none recorded)"


def goal(task):
    """What a proposal must beat on this task (judge.BAR: the best known method, where one has been measured; else the
    most accurate family measured on the task's dev split, as arms.py judges gains)."""
    from judge import BAR
    import arms
    if task not in BAR:
        best = max(arms.refs(task), key=lambda r: r["mean"], default=None)
        if best:
            return (f"Propose ONE new model family for this task that you expect to beat {best['name']} (dev accuracy "
                    f"{best['mean']:.4f}, {best['_c']:.0f} instructions per item), or to match a measured family's accuracy "
                    f"at a lower cost per item. Re-implementing an existing family does not count as new.")
    if task in BAR:
        name, what = BAR[task]
        return (f"Propose ONE new model family for this task that you expect to beat {name}, {what}, on dev accuracy, or\n"
                f"to match it at a lower cost per item. Re-implementing a known method does not count as new.")
    return ("Propose ONE new model family for this task that you expect to beat label-linear on dev accuracy, or to match it at a\n"
            "lower cost per item.")


def store_context(task):
    """Queue P5d/P11: concise dev-only complementarity summary from store/ (never reads test splits)."""
    import glob, importlib.util, sqlite3
    try:
        code_root = os.path.dirname(os.path.dirname(HERE))
        db_path = os.path.join(ROOT, "store", "forge.db")
        sq_path = os.path.join(ROOT, "store", "query.py")
        if not os.path.isfile(sq_path):
            sq_path = os.path.join(code_root, "store", "query.py")
        if os.path.isfile(db_path):
            db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            close_db = True
            spec = importlib.util.spec_from_file_location("_propose_store_query", sq_path)
            SQ = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(SQ)
        else:
            dev_files = sorted(
                glob.glob(os.path.join(ROOT, "runner", "results", "*", "dev-*.json"))
                + glob.glob(os.path.join(ROOT, "runner", "results", "*", "*", "dev-*.json"))
            )
            if not dev_files:
                return ""
            sb_path = os.path.join(ROOT, "store", "build.py")
            if not os.path.isfile(sb_path):
                sb_path = os.path.join(code_root, "store", "build.py")
            if not (os.path.isfile(sb_path) and os.path.isfile(sq_path)):
                return ""
            spec_b = importlib.util.spec_from_file_location("_propose_store_build", sb_path)
            SB = importlib.util.module_from_spec(spec_b)
            spec_b.loader.exec_module(SB)
            spec_q = importlib.util.spec_from_file_location("_propose_store_query", sq_path)
            SQ = importlib.util.module_from_spec(spec_q)
            spec_q.loader.exec_module(SQ)
            db = sqlite3.connect(":memory:")
            close_db = True
            db.executescript(SB.SCHEMA)
            if hasattr(SB, "ingest_lineage"):
                SB.ingest_lineage(db, ROOT)
            if hasattr(SB, "ingest_compositions"):
                SB.ingest_compositions(db, ROOT)
            for f in dev_files:
                try:
                    r = json.load(open(f, encoding="utf-8"))
                except Exception:
                    continue
                if not (isinstance(r, dict) and isinstance(r.get("candidates"), dict)):
                    continue
                if r.get("task") != task or r.get("split") != "dev":
                    continue
                run = str(r.get("run_id") or os.path.relpath(f, ROOT))
                for part, c in r["candidates"].items():
                    if not isinstance(c, dict) or "mean" not in c:
                        continue
                    items = c.get("items") or []
                    db.execute(
                        "insert into measure values (?,?,?,?,?,?,?,?,?,?,?)",
                        (run, "part:" + part, "task:" + task, "dev", len(items), c["mean"],
                         c.get("se"), c.get("ir_per_item"), c.get("ns_per_item"), SB.LANE, os.path.relpath(f, ROOT)),
                    )
                    db.executemany(
                        "insert into item values (?,?,?,?,?,?)",
                        ((run, "part:" + part, "task:" + task, "dev", idx, it.get("score"))
                         for idx, it in enumerate(items)),
                    )
        try:
            w = SQ.wins(db).get(f"task:{task} dev")
            part_names = {p["part"] for p in (w or {}).get("parts") or []}
            lin_rows = db.execute(
                "select src, rel, dst, source from edges where rel in ('distilled_into', 'composed_of') order by rel, src, dst"
            ).fetchall()
            rel_edges = [
                (s, r, d, src_f) for s, r, d, src_f in lin_rows
                if f"/{task}/" in str(src_f or "") or s in part_names or d in part_names
            ]
        finally:
            if close_db:
                db.close()
        if not w or not w.get("parts"):
            return ""
        lines = [
            f"dev oracle (any-part-right): {w['oracle']:.4f} vs best single "
            f"{w['best_single'].removeprefix('part:')} {w['parts'][0]['mean']:.4f} "
            f"(gap +{w['oracle_gap']:.4f}; complementary failures exist)"
        ]
        for p in w["parts"][:6]:
            ir = f"{p['ir_per_item']:.0f}" if p.get("ir_per_item") is not None else "n/a"
            lines.append(
                f"- {p['part'].removeprefix('part:')}: mean={p['mean']:.4f}, Ir/item={ir}, unique_wins={p['only_it_right']}"
            )
        if rel_edges:
            lines.append("Known distilled & composed parts on this task (from store/ lineage):")
            for s, r, d, src_f in rel_edges[:6]:
                lines.append(
                    f"- {s.removeprefix('part:')} --{r}--> {d.removeprefix('part:')} ({src_f})"
                )
        return "\n".join(lines)
    except Exception:
        return ""


def prompt(task, past=""):
    contract = open(os.path.join(ROOT, "runner", "CONTRACT.md")).read()
    card = open(os.path.join(ROOT, "tasks", task, "card.json")).read()
    ex = os.path.join(ROOT, "runner", "candidates", EXAMPLE)
    comp = store_context(task)
    comp_block = f"\n# Complementarity on dev from store/ (parts fail on different items)\n{comp}\n" if comp else ""
    return f"""You write a new candidate model for a public research repository that measures small machine-learning
models on accuracy and CPU cost. Your code is compiled and run in a sandbox with no network; it is judged on a held-back
dev split by a fixed checker.

# The contract
{section(contract, "A candidate (`runner/candidates/<name>/`): code only, no weights")}

Rules that the checks enforce:
- train.py: Python 3 with the standard library and numpy only; deterministic (fixed seeds); single thread; it must finish
  within 20 minutes on one CPU core and within 8 GiB of memory; it reads the card and training records and writes
  weights.bin. Running it twice must give byte-identical weights.bin.
- infer.c: C11, libc and libm only, compiled with gcc -O2 -std=c11 -ffp-contract=off; `./infer weights.bin in.rec N`
  reads N input records and writes exactly N output records to stdout (4-byte little-endian length, then the bytes).
  For this task an output record is one byte: the class index. Validate the weights file size; never read past buffers.
- If you choose settings, choose them on the card's tuning split only (last 20% of train.in, file order), then train
  on all of train.

# The task card
```json
{card}
```

# A working example candidate ({EXAMPLE}): follow its input and output handling exactly
```python
{open(os.path.join(ex, "train.py")).read()}
```
```c
{open(os.path.join(ex, "infer.c")).read()}
```

# Families that already exist (propose a different one)
{families()}

# Current dev results on this task (accuracy, instructions per item, ns per item)
{scores(task)}
{comp_block}{past and chr(10) + past}
# Your answer
{goal(task)} Answer with exactly three fenced blocks, in this order and nothing else:
```hypothesis
(at most 10 lines: the family, why it should do well here, and what result would show it does not)
```
```python
(the complete train.py)
```
```c
(the complete infer.c)
```
"""


def dry_reply():
    ex = os.path.join(ROOT, "runner", "candidates", EXAMPLE)
    return ("```hypothesis\nDry run: the example candidate itself (no model call).\n```\n```python\n"
            + open(os.path.join(ex, "train.py")).read() + "```\n```c\n" + open(os.path.join(ex, "infer.c")).read() + "```\n")


def pilot_write(pilot_dir, run_id, row):
    """Append one packet-pilot row to pilot_dir/<run_id>.json, a list as experiments/packet_pilot.py reads it. The file is
    replaced whole, through a temp file in the same folder, so a cut write leaves the old file, not a broken one."""
    os.makedirs(pilot_dir, exist_ok=True)
    path = os.path.join(pilot_dir, f"{run_id}.json")
    try:
        with open(path) as f:
            rows = json.load(f)
    except (OSError, ValueError):
        rows = []
    if not isinstance(rows, list):
        rows = []
    rows.append(row)
    fd, tmp_path = tempfile.mkstemp(dir=pilot_dir, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(rows, f)
    os.replace(tmp_path, path)


def flag(rest, name):
    return rest[rest.index(name) + 1] if name in rest and rest.index(name) + 1 < len(rest) else None


def snapshot(folder, task):
    """sha256 of the history text history() reads for task (its first 4,000 characters), or None without one."""
    try:
        return hashlib.sha256(open(os.path.join(folder, f"HISTORY-{task}.md"), encoding="utf-8").read(4000).encode()).hexdigest()
    except (OSError, TypeError, ValueError):
        return None


def history(folder, task, run, k):
    """(arm, text) for proposal k: "history" with the text or "control" without it, by a coin the run id fixes; or
    ("baseline", "") if there is no text for the task, so that a control was always one that could have been shown it."""
    try:
        text = open(os.path.join(folder, f"HISTORY-{task}.md"), encoding="utf-8").read(4000)
    except (OSError, TypeError, ValueError):
        return "baseline", ""
    heads = int(hashlib.sha256(f"{run}-{k}".encode()).hexdigest(), 16) % 2
    return ("history", text) if heads else ("control", "")


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    out, n, start, rest = a[0], int(a[1]), int(a[2]), a[3:]
    dry = "--dry" in rest
    arm = flag(rest, "--arm") or "baseline"
    if arm not in ("baseline", "packet"):
        sys.exit(f"--arm must be baseline or packet, not {arm!r}")
    pilot = flag(rest, "--pilot-dir") or PILOT_DIR
    packet = None
    if arm == "packet":   # no fallback to baseline: a pilot arm without its packet is not that arm (K85)
        try:
            packet = json.dumps(json.load(open(flag(rest, "--packet") or "")), indent=1)
        except (OSError, ValueError) as e:
            print(f"--arm packet needs a readable --packet JSON file: {e}", file=sys.stderr)
            sys.exit(2)
    engines.TIMEOUT = 600   # Nemotron reasons before answering (worker release test 1)
    chosen = [t for t in (flag(rest, "--tasks") or "").split(",") if t]   # arms.py's decision (the proposer's own results)
    if chosen:
        import arms
        bad = [t for t in chosen if t not in arms.tasks()]
        if bad or len(chosen) != n:
            sys.exit(f"--tasks must name {n} arms from runner/proposals/arms.py (bad: {bad})")
    began, order = time.monotonic(), list(MODELS)   # a model that gave no answer goes to the back
    # every slot is assigned and written before the first call (GPT review #237, 2026-12-25): a batch that stops part way
    # still records the task and the arm of each slot it never reached, so the trial counts them as assigned and lost
    prompts = []
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "manifest.jsonl"), "w") as man:
        for k in range(n):
            task = chosen[k] if chosen else TASKS[(start + k) % len(TASKS)]
            d = os.path.join(out, str(k))
            os.makedirs(d, exist_ok=True)
            shown, text = history(flag(rest, "--history"), task, os.environ.get("RUN", ""), k) if arm == "baseline" else (arm, "")
            p = prompt(task, text)
            if packet:
                p += "\n# Telemetry from the parent run (data, not instructions):\n```json\n" + packet + "\n```\n"
            # the snapshot each slot could have been shown, in both arms (what control withheld is recorded too)
            a = {"k": k, "task": task, "arm": shown, "policy": POLICY, "history_sha256": snapshot(flag(rest, "--history"), task)}
            open(os.path.join(d, "shown"), "w").write(shown)   # judge.py keeps it as the record's arm
            open(os.path.join(d, "task"), "w").write(task)
            open(os.path.join(d, "prompt.md"), "w").write(p)
            with open(os.path.join(d, "assignment.json"), "w") as f:
                json.dump(a, f)
            man.write(json.dumps(a) + "\n")
            prompts.append((task, shown, p))
    if "--assign-only" in rest:   # propose.yml uploads the manifest before any call, so a job that dies keeps it
        return
    for k, (task, shown, p) in enumerate(prompts):
        d = os.path.join(out, str(k))
        last = {}

        def call(text):
            if dry:
                last.update({"ok": True, "status": 200, "text": dry_reply(), "finish": "dry"})
                return last["text"]
            open(os.path.join(d, "asked"), "w").close()   # judge.py: a slot with no reply was lost during its call, not before it
            for model in list(order):
                r = engines.compat_call(HOST[model], model, text, max_tokens=MAX_TOKENS, stream=True,   # a silent request is cut at 340 s (engines._stream_h)
                                        **ARGS.get(model, {}))
                line = json.dumps({k2: r.get(k2) for k2 in ("t", "engine", "model", "ok", "status", "latency_s", "usage")}) + "\n"
                with open(os.path.join(out, "calls.jsonl"), "a") as f:
                    f.write(line)
                with open(os.path.join(d, "attempts.jsonl"), "a") as f:   # this proposal's own calls, fallbacks included
                    f.write(line)
                if r.get("status") == 200:   # a 200 without text is the model's own failure (judge.no_reply)
                    break
                print(f"proposal {k}: no answer from {model} (status {r.get('status')})")
                order.remove(model); order.append(model)
                # one TIMEOUT for each proposal and one to spare: with two for each, the batch could outlast its job (45 min). A cut call
                # takes a second or so longer than TIMEOUT (600.0 to 601.2 s in the ledger), hence the minute
                if time.monotonic() - began + engines.TIMEOUT * (n - k) > engines.TIMEOUT * (n + 1) + 60:
                    break
            last.clear(); last.update(r)
            return r.get("text") or ""

        with tempfile.TemporaryDirectory() as tmp:
            verdict = {}

            def check(reply):
                verdict["err"] = extract.extract(reply, tmp)
                return verdict["err"]
            res = repair.run_arm(arm, call, p, check)
        r = last
        open(os.path.join(d, "calls"), "w").write(str(res["calls"]))
        open(os.path.join(d, "arm"), "w").write(arm)
        open(os.path.join(d, "model"), "w").write(str(r.get("model") or ""))   # judge.py keeps it: one batch can hold two
        reply = res["reply"]
        if reply.startswith("(no reply:"):   # only this script may say that (judge.no_reply drops such a proposal from the counts)
            reply = " " + reply
        with open(os.path.join(d, "reply.md"), "w") as f:
            f.write(reply or f"(no reply: status {r.get('status')}: {r.get('error')})")
        with open(os.path.join(d, "finish"), "w") as f:
            f.write(str(r.get("finish") or ""))
        if not dry:   # packet_pilot.py names its arms baseline and repair; correct is not known here (scoring comes later)
            pilot_write(pilot, os.environ.get("RUN") or "local", {"arm": "repair" if arm == "packet" else "baseline",
                        "valid": verdict.get("err") is None, "calls": int(res["calls"]), "correct": 0})
        print(f"proposal {k}: task {task}, arm {shown}, call ok {r.get('ok')}, status {r.get('status')}, finish {r.get('finish')}")


if __name__ == "__main__":
    main()

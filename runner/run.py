#!/usr/bin/env python3
"""The general runner (queue P2; runner/CONTRACT.md): train, run, check and meter any candidate on any task card.

    python3 runner/run.py evaluate --data BUILT --task NAME --cand NAME... [--split dev] [--rounds 5] [--seed 1]
                                   [--plan SEQ] [--framework-dir DIR]... --out RESULT.json [--records DIR]
    python3 runner/run.py reproduce --data BUILT --task NAME --cand NAME... [--framework-dir DIR]...

BUILT is tasks/build.py's output. Nothing here knows any task: the card names the checker, the output bound, the
floor and the baselines. Reuses loop.py by import (not edited): its jail (bwrap, else confine) through runner/jail.py, which adds Q10's
limits and seccomp filter, its trusted timer and its counter call pattern.
  - train: the candidate's train.py, jailed, sees only train.py, card.json, train.in and train.key (plus read-only
    --framework-dir mounts at /fw on PYTHONPATH for framework-lane candidates).
  - outputs: one jailed run of infer (pure) or predict.py (framework) on the split, pinned to one CPU; the bytes it
    writes must be exactly one record per item, each within the card's bound; the checker scores each item (0..1).
  - instructions (pure lane only): counter/count.py (cachegrind, reference cache) on the same jailed run at N and N = 0.
  - wall_s & maxrss_kb (framework lane): measured inside the jail by meter.c (wait4 ru_maxrss + CLOCK_MONOTONIC);
    cachegrind is skipped (instructions: null), and framework candidates are never ranked against pure candidates
    without an explicit stated rule.
  - native time: the timed run at N and at 0, R rounds, candidates in a fresh random order each round.
  - --split test refuses unless ledger entry SEQ is a plan freezing every digest `digests` gives now, the ledger
    verifies, and each candidate's training reproduces byte for byte here.
Exit codes: 0 done; 1 a check failed (see the message); 3 failure.
"""
import argparse, base64, hashlib, json, math, os, random, re, shutil, statistics, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "loop"))
sys.path.insert(0, HERE)
import jail as J  # noqa: E402  (loop's jail plus Q10's limits)
import loop as L  # noqa: E402
import records  # noqa: E402
import feedback as FB  # noqa: E402  (labelled-feedback mode, CONTRACT.md design B; K98, K100)

TASKS = os.path.join(REPO, "tasks")
CANDS = os.path.join(HERE, "candidates")
CODE = ("train.py", "infer.c")
FRAMEWORK_CODE = ("train.py", "predict.py")
CAND_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
FORBIDDEN_FW_ROOTS = ("/", "/proc", "/sys", "/dev")
Failed = L.Failed
LOOKAHEAD_BUDGET_S = 3000  # 50 min, under the 60-min job timeout of tests.yml and gate.yml

METER_C = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "seccomp_filter.h"

#define OUTPUT_LIMIT (16U * 1024U * 1024U)

int main(int argc, char **argv) {
  if (argc < 3) return 120;
  if (prctl(PR_SET_DUMPABLE, 0) != 0) return 121;
  cpu_set_t set; CPU_ZERO(&set); CPU_SET(atoi(argv[1]), &set);
  if (sched_setaffinity(0, sizeof set, &set) != 0) return 122;
  int p[2];
  if (pipe2(p, O_CLOEXEC) != 0) return 123;
  int devnull = open("/dev/null", O_RDWR | O_CLOEXEC);
  if (devnull < 0) return 124;
  size_t cap = OUTPUT_LIMIT, len = 0;
  char *buf = malloc(cap);
  if (!buf) return 126;
  pid_t parent = getpid();
  struct timespec t0, t1;
  clock_gettime(CLOCK_MONOTONIC, &t0);
  pid_t pid = fork();
  if (pid < 0) return 125;
  if (pid == 0) {
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) _exit(126);
    dup2(devnull, 0); dup2(p[1], 1); dup2(devnull, 2);
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || exagium_seccomp((uint32_t)getpid())) _exit(125);
    execvp(argv[2], argv + 2);
    _exit(127);
  }
  close(p[1]);
  int overflow = 0;
  for (;;) {
    if (len == cap) {
      char extra;
      ssize_t r = read(p[0], &extra, 1);
      if (r < 0 && errno == EINTR) continue;
      if (r != 0) overflow = 1;
      break;
    }
    ssize_t r = read(p[0], buf + len, cap - len);
    if (r < 0 && errno == EINTR) continue;
    if (r < 0) { overflow = 1; break; }
    if (r == 0) break;
    len += (size_t)r;
  }
  if (overflow) {
    kill(pid, SIGKILL);
    int ignored;
    struct rusage discarded;
    while (wait4(pid, &ignored, 0, &discarded) < 0 && errno == EINTR) {}
    close(p[0]);
    fprintf(stderr, "exagium-meter: output limit exceeded (%u bytes)\n", OUTPUT_LIMIT);
    free(buf);
    return 124;
  }
  int status;
  struct rusage ru;
  pid_t wret;
  while ((wret = wait4(pid, &status, 0, &ru)) < 0 && errno == EINTR) {}
  if (wret != pid) { free(buf); return 127; }
  close(p[0]);
  clock_gettime(CLOCK_MONOTONIC, &t1);
  long long ns = (long long)(t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec);
  if (len && fwrite(buf, 1, len, stdout) != len) { free(buf); return 128; }
  free(buf);
  long long cpu = ((long long)ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1000000000LL
                + ((long long)ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1000LL;
  long long maxrss_kb = (long long)ru.ru_maxrss;
  if (printf("\nexagium-meter %lld %d %lld %lld\n",
             ns, WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status), cpu, maxrss_kb) < 0
      || fflush(stdout) != 0) {
    return 128;
  }
  return 0;
}
"""


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rel(p):
    return os.path.relpath(os.path.abspath(p), REPO)


def task(name, data):
    card_path = os.path.join(TASKS, name, "card.json")
    card = json.load(open(card_path))
    d = os.path.join(data, name)
    for f, want in card["data"].items():
        if sha_file(os.path.join(d, f)) != want:
            raise Failed(f"{name}: built {f} does not match the card's digest; rebuild with tasks/build.py")
    checker = (os.path.join(HERE, "checkers", "label.py") if card["checker"] == "label"
               else os.path.join(TASKS, name, card["checker"]))
    return dict(name=name, card=card, card_path=card_path, dir=d, checker=checker)


def cand(name):
    if os.path.sep in name:
        d = os.path.abspath(name)
        cname = os.path.basename(d.rstrip(os.sep))
    else:
        d = os.path.join(CANDS, name)
        cname = name
    if not CAND_NAME_RE.fullmatch(cname):
        raise Failed(f"candidate {name!r}: invalid candidate name")
    if not os.path.isdir(d):
        raise Failed(f"candidate {cname}: directory not found ({d})")
    has_infer = os.path.lexists(os.path.join(d, "infer.c"))
    has_predict = os.path.lexists(os.path.join(d, "predict.py"))
    if has_infer and has_predict:
        raise Failed(f"candidate {cname}: ambiguous lane (has both infer.c and predict.py)")
    if not has_infer and not has_predict:
        raise Failed(f"candidate {cname}: needs either infer.c (pure) or predict.py (framework)")
    lane = "framework" if has_predict else "pure"
    files = FRAMEWORK_CODE if lane == "framework" else CODE
    for f in files:
        p = os.path.join(d, f)
        if os.path.islink(p) or not os.path.isfile(p):
            raise Failed(f"candidate {cname}: needs a regular {f}")
    extra = sorted(set(os.listdir(d)) - set(files) - {"README.md"})
    if extra:
        raise Failed(f"candidate {cname}: unexpected files {extra}")
    return dict(name=cname, dir=d, lane=lane, files=files)


def _paths_overlap(a, b):
    return a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep)


def resolve_framework_dirs(raw_dirs=None, data_dir=None):
    dirs = list(raw_dirs) if raw_dirs else []
    if not dirs and os.environ.get("EXAGIUM_FRAMEWORK_DIR"):
        dirs = [p for p in os.environ["EXAGIUM_FRAMEWORK_DIR"].split(os.pathsep) if p]
    repo_real = os.path.realpath(REPO)
    data_real = os.path.realpath(data_dir) if data_dir else None
    out, seen = [], set()
    for p in dirs:
        rp = os.path.realpath(p)
        if not os.path.isdir(rp):
            raise Failed(f"--framework-dir is not a directory: {p}")
        if rp in FORBIDDEN_FW_ROOTS or any(rp.startswith(r + os.sep) for r in FORBIDDEN_FW_ROOTS if r != "/"):
            raise Failed(f"--framework-dir cannot be system path: {p}")
        if _paths_overlap(rp, repo_real):
            raise Failed(f"--framework-dir overlaps repository: {p}")
        if data_real and _paths_overlap(rp, data_real):
            raise Failed(f"--framework-dir overlaps --data: {p}")
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return out


def framework_jail_setup(fw_dirs):
    binds = []
    mounts = []
    is_confine = L.JAIL.get("mode") == "confine"
    for i, p in enumerate(fw_dirs):
        dst = "/fw" if i == 0 else f"/fw{i}"
        binds.append((p, dst, False))
        mounts.append((p, dst))
        if not is_confine:
            for dp, _, fn in os.walk(p):
                for f in fn:
                    if f.lower().startswith(L.MASK_NAMES):
                        rel_path = os.path.relpath(os.path.join(dp, f), p).replace(os.sep, "/")
                        binds.append(("/dev/null", f"{dst}/{rel_path}", False))
    py_paths = [p for p, _ in mounts] if is_confine else [dst for _, dst in mounts]
    return binds, py_paths


def _jail_with_pythonpath(cmd, binds, timeout, py_paths=(), **kwargs):
    if not py_paths:
        return J.jail(cmd, binds, timeout, **kwargs)
    had = "PYTHONPATH" in L.ENV
    prev = L.ENV.get("PYTHONPATH")
    L.ENV["PYTHONPATH"] = os.pathsep.join(list(py_paths) + ([prev] if prev else []))
    try:
        return J.jail(cmd, binds, timeout, **kwargs)
    finally:
        if had:
            L.ENV["PYTHONPATH"] = prev
        else:
            L.ENV.pop("PYTHONPATH", None)


def digests(t, cands):
    tools = [os.path.abspath(__file__), os.path.join(HERE, "records.py"), os.path.join(HERE, "jail.py"),
             os.path.join(HERE, "limits.c"), os.path.join(HERE, "feedback.py"), t["checker"], t["card_path"],
             os.path.join(REPO, "loop", "loop.py"), L.TIMER, L.CONFINE, L.SECCOMP, L.COUNT, L.RECORD]
    out = [{"name": rel(p), "sha256": sha_file(p)} for p in tools]
    out += [{"name": f"built/{t['name']}/{f}", "sha256": h} for f, h in sorted(t["card"]["data"].items())]
    for c in cands:
        files = c.get("files") or (FRAMEWORK_CODE if c.get("lane") == "framework" else CODE)
        out += [{"name": rel(os.path.join(c["dir"], f)), "sha256": sha_file(os.path.join(c["dir"], f))} for f in files]
    return out


def require_plan(seq, t, cands):
    path = os.path.join(REPO, "ledger", "entries", f"{seq:06d}.json")
    if not os.path.isfile(path):
        raise Failed(f"no ledger entry {seq}")
    e = json.load(open(path, "rb"))
    if e.get("kind") != "plan":
        raise Failed(f"ledger entry {seq} is not a plan")
    have = {(x["name"], x["sha256"]) for x in e["body"].get("inputs", [])}
    missing = [x["name"] for x in digests(t, cands) if (x["name"], x["sha256"]) not in have]
    if missing:
        raise Failed(f"plan {seq} does not freeze these as they are now: {', '.join(missing)}")
    for sub in ("verify", "check-anchors"):
        r = subprocess.run([sys.executable, "-I", L.RECORD, sub], capture_output=True, text=True, cwd=REPO)
        if r.returncode:
            raise Failed(f"record.py {sub} exit {r.returncode}: the plan can't be trusted here\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    return {"seq": seq, "sha256": sha_file(path)}


def train(c, t, fw_dirs=()):
    """Jailed training; returns the weights' bytes."""
    is_fw = c.get("lane") == "framework"
    fw_binds, py_paths = framework_jail_setup(fw_dirs) if (is_fw and fw_dirs) else ([], [])
    with tempfile.TemporaryDirectory(prefix="exagium-rtrain-") as sb:
        shutil.copyfile(os.path.join(c["dir"], "train.py"), os.path.join(sb, "train.py"))
        shutil.copyfile(t["card_path"], os.path.join(sb, "card.json"))
        for f in ("train.in", "train.key"):
            shutil.copyfile(os.path.join(t["dir"], f), os.path.join(sb, f))
        r = _jail_with_pythonpath(
            [sys.executable, "-s", "-P", "train.py", "card.json", "train.in", "train.key", "weights.bin"],
            [(sb, "/w", True), *fw_binds], L.TRAIN_TIMEOUT, py_paths=py_paths)
        if r.returncode:
            raise Failed(f"{c['name']} on {t['name']}: train.py exited {r.returncode}:\n{r.stderr.decode(errors='replace')[-2000:]}")
        w = os.path.join(sb, "weights.bin")
        if os.path.islink(w) or not os.path.isfile(w):
            raise Failed(f"{c['name']} on {t['name']}: train.py wrote no weights.bin")
        return open(w, "rb").read()


def build_meter(out):
    src = out + ".c"
    with open(src, "w") as f:
        f.write(METER_C)
    r = subprocess.run(["gcc", "-O2", "-std=c11", "-I", os.path.dirname(L.SECCOMP), "-o", out, src],
                       capture_output=True, text=True, env=L.ENV)
    if r.returncode:
        raise Failed(f"meter.c does not compile:\n{r.stderr}")


def predict_timed(c, inp, n, meter, cpu, fw_dirs=()):
    """One jailed framework-lane run under meter: (output bytes, ns, maxrss_kb)."""
    fw_binds, py_paths = framework_jail_setup(fw_dirs) if fw_dirs else ([], [])
    with tempfile.TemporaryDirectory(prefix="exagium-rfw-") as w:
        shutil.copy2(os.path.join(c["dir"], "predict.py"), os.path.join(w, "predict.py"))
        shutil.copy2(c["weights_path"], os.path.join(w, "weights.bin"))
        shutil.copy2(meter, os.path.join(w, "meter"))
        shutil.copy2(inp, os.path.join(w, "in.rec"))
        r = _jail_with_pythonpath(
            ["./meter", str(cpu), sys.executable, "-s", "-P", "predict.py", "weights.bin", "in.rec", str(n)],
            [(w, "/w", False), *fw_binds], 1800, py_paths=py_paths, seccomp=False)
    if r.returncode == 124:
        raise Failed("%s: meter output limit exceeded (%d bytes)" % (c["name"], L.TIMER_OUTPUT_LIMIT))
    out, sep, tail = r.stdout.rpartition(b"\nexagium-meter ")
    f = tail.split()
    if r.returncode or not sep or len(f) != 4 or not tail.endswith(b"\n") or not all(x.isdigit() for x in f):
        raise Failed(f"{c['name']}: meter failed (exit {r.returncode}): {r.stderr.decode(errors='replace')[-500:]}")
    ns, status, cpu_ns, maxrss_kb = (int(x) for x in f)
    if status:
        raise Failed(f"{c['name']}: predict.py exited {status}: {r.stderr.decode(errors='replace')[-500:]}")
    if cpu_ns > L.CPU_SLACK[0] * ns + L.CPU_SLACK[1]:
        raise Failed(f"{c['name']}: used more than one CPU ({cpu_ns} ns CPU in {ns} ns wall)")
    return out, ns, maxrss_kb


def timed(c, inp, n, timer, cpu):
    """One jailed run under loop's timer: (output bytes, ns)."""
    with tempfile.TemporaryDirectory(prefix="exagium-rrun-") as w:
        shutil.copy2(c["exe"], os.path.join(w, "infer"))
        shutil.copy2(c["weights_path"], os.path.join(w, "weights.bin"))
        shutil.copy2(timer, os.path.join(w, "timer"))
        shutil.copy2(inp, os.path.join(w, "in.rec"))
        # the timer forks, so it runs without the filter and adds it to its child, in both jail modes (Q10)
        r = J.jail(["./timer", "--seccomp", str(cpu), "./infer", "weights.bin", "in.rec", str(n)], [(w, "/w", False)],
                   1800, seccomp=False)
    if r.returncode == 124:
        raise Failed("%s: timer output limit exceeded (%d bytes)" % (c["name"], L.TIMER_OUTPUT_LIMIT))
    out, sep, tail = r.stdout.rpartition(b"\nexagium-timer ")
    f = tail.split()
    if r.returncode or not sep or len(f) != 4 or not tail.endswith(b"\n") or not all(x.isdigit() for x in f[:3]) \
            or not (f[3].isdigit() or f[3] == b"-1"):
        raise Failed(f"{c['name']}: timer failed (exit {r.returncode}): {r.stderr.decode(errors='replace')[-300:]}")
    ns, status, cpu_ns, pids = (int(x) for x in f)
    if status:
        raise Failed(f"{c['name']}: infer exited {status}")
    if pids != -1:   # -1: the child ran under the seccomp filter, which refuses every new process or thread
        raise Failed(f"{c['name']}: the timer did not filter its child (pids {pids})")
    if cpu_ns > L.CPU_SLACK[0] * ns + L.CPU_SLACK[1]:
        raise Failed(f"{c['name']}: used more than one CPU ({cpu_ns} ns CPU in {ns} ns wall)")
    return out, ns


def count(c, inp, n, outdir):
    """Counter record for one jailed run (loop.count's pattern with record files): returns (Ir, stdout sha256).
    Only exit 0 is a clean count: count.py exits 1 when reps differ, stdout differs between reps, or the program
    issued client requests that could switch counting off (GLM F051)."""
    os.makedirs(outdir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="exagium-rcnt-") as tool:
        for src, name in ((c["exe"], "infer"), (c["weights_path"], "weights.bin"), (L.COUNT, "count.py"), (inp, "in.rec")):
            shutil.copy2(src, os.path.join(tool, name))
        tail = ["--reps", "2", "--input", "/tool/infer", "--input", "/tool/weights.bin", "--input", "/tool/in.rec", "--",
                "./infer", "weights.bin", "in.rec", str(n)]
        if L.JAIL["mode"] == "confine":
            ro = [x for flag, p in L.read_allow() for x in (("--confine-ro", p) if flag == "--ro" else ("--confine-ls", p))]
            with tempfile.TemporaryDirectory(prefix="exagium-rcnt-cwd-") as cwd:
                r = subprocess.run([sys.executable, "-I", os.path.join(tool, "count.py"), "--stdout-record",
                                    "--confine", L.JAIL["confine"], *ro, *[x.replace("/tool", tool, 1) for x in tail]],
                                   capture_output=True, timeout=3600, cwd=cwd, env=dict(L.ENV, HOME=cwd, TMPDIR=cwd))
        else:
            # count.py forks valgrind, so it runs under the rlimits only and starts valgrind inside confine (runner/jail.py)
            r = J.jail([sys.executable, "-I", "/tool/count.py", "--stdout-record", "--single-process",
                        *J.counter_confine("/tool"), *tail],
                       [(tool, "/tool", False)], 3600, cwd="/tmp", seccomp=False)
    if r.returncode != 0 or r.stdout.count(b"\n") != 1:
        raise Failed(f"{c['name']}: counter failed (exit {r.returncode}):\n{r.stderr.decode(errors='replace')[-1000:]}")
    rec = json.loads(r.stdout)
    body = {k: v for k, v in rec.items() if k != "digest_sha256"}
    if L.sha256_bytes(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()) != rec["digest_sha256"]:
        raise Failed(f"{c['name']}: counter record digest does not match")
    path = os.path.join(outdir, f"{c['name']}-n{n}-{rec['digest_sha256'][:16]}.json")
    with open(path, "wb") as f:
        f.write(r.stdout)
    return rec["reps"][0]["counts"]["Ir"], rec["reps"][0]["stdout_sha256"], {"name": os.path.basename(path),
                                                                           "sha256": hashlib.sha256(r.stdout).hexdigest()}


def check(t, split, out, inp=None, key=None):
    """Score the candidate's output bytes with the task's checker: per-item dicts. inp/key override the split's files."""
    n = t["card"]["items"][split]
    inp = inp or os.path.join(t["dir"], f"{split}.in")
    key = key or os.path.join(t["dir"], f"{split}.key")
    try:
        records.unpack(out, max_len=t["card"]["output"]["max_len"], count=n)
    except ValueError as e:
        raise Failed(f"output is malformed: {e}")
    with tempfile.NamedTemporaryFile(prefix="exagium-out-", delete=False) as f:
        f.write(out)
    try:
        r = subprocess.run([sys.executable, "-I", t["checker"], inp, key, f.name], capture_output=True, text=True, timeout=3600)
    finally:
        os.unlink(f.name)
    if r.returncode:
        raise Failed(f"checker rejected the output (exit {r.returncode}): {r.stderr[-500:]}")
    items = [json.loads(line) for line in r.stdout.splitlines()]
    if len(items) != n or not all(0 <= x["score"] <= 1 for x in items):
        raise Failed(f"checker gave {len(items)} scores for {n} items, or a score outside 0..1")
    return items


def is_feedback(c, card):
    """Labelled-feedback candidates (CONTRACT.md design B) are named online-*: they get x1,k1,x2,k2,... and run only on a
    card with "feedback": true. Other candidates on such a card (its baselines) get the split's items alone, as before."""
    if c["name"].startswith("online-") and not card.get("feedback"):
        raise Failed(f"{c['name']}: a labelled-feedback candidate needs a card with \"feedback\": true")
    return c["name"].startswith("online-")


def flip_label(k):
    """A different valid key: the label byte flipped (k[0] ^ 1), as K101's rule states."""
    return bytes([k[0] ^ 1]) + k[1:]


def alt_key_for(card):
    """K154: the look-ahead check's alternate key rule comes from the task card."""
    if card.get("alt_key") == "next":
        classes = card["classes"]
        return lambda k: bytes([(k[0] + 1) % classes]) + k[1:]
    if card.get("classes") == 2 and card.get("alt_key") in (None, "flip"):
        return flip_label
    raise Failed(f"feedback task with {card.get('classes')} classes needs an \"alt_key\" rule on its card")


def lookahead_check(base, rerun, keys, n, seed, c=5, alt=flip_label, budget_s=None, clock=time.monotonic):
    """Look-ahead check (design B): at c seeded cuts m, rerun(keys') with every key from m on replaced must leave outputs
    0..m byte-identical. base: the original run's output records; rerun: keys -> output records. -> (cuts, first flagged
    cut or None)."""
    cuts = FB.cuts(n, c, seed)
    first = True
    for m in cuts:
        start = clock()
        out = rerun(FB.perturb_from(keys, m, alt))
        elapsed = clock() - start
        if FB.lookahead_flag(base, out, m):
            return cuts, m
        if first:
            first = False
            if budget_s is not None and elapsed * len(cuts) > budget_s:
                raise Failed('invalid: look-ahead check exceeds budget')
    return cuts, None


def mean_se(xs):
    m = statistics.fmean(xs)
    return m, (statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else None)


def prepare(a):
    t = task(a.task, a.data)
    if len(set(a.cand)) != len(a.cand):   # F057: a repeated name would silently overwrite its result
        raise Failed("candidate names must be unique")
    cs = [cand(x) for x in a.cand]
    if len({c["name"] for c in cs}) != len(cs):
        raise Failed("candidate names must be unique")
    return t, cs


def cmd_reproduce(a):
    jail = J.check()
    fw_dirs = resolve_framework_dirs(getattr(a, "framework_dir", None), data_dir=a.data)
    t, cs = prepare(a)
    out = []
    for c in cs:
        w1, w2 = train(c, t, fw_dirs=fw_dirs), train(c, t, fw_dirs=fw_dirs)
        out.append(dict(candidate=c["name"], task=t["name"], lane=c["lane"],
                        sha256=[hashlib.sha256(w).hexdigest() for w in (w1, w2)],
                        identical=w1 == w2, jail=jail))
        print(f"{c['name']:14s} {t['name']:10s} identical={w1 == w2}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    if not all(x["identical"] for x in out):
        raise Failed("training is not deterministic for: " + ", ".join(x["candidate"] for x in out if not x["identical"]))


def cmd_evaluate(a):
    jail = J.check()
    fw_dirs = resolve_framework_dirs(getattr(a, "framework_dir", None), data_dir=a.data)
    t, cs = prepare(a)
    card = t["card"]
    cand_names = {c["name"] for c in cs}
    missing = [b for b in card["baselines"] if b not in cand_names]
    if missing:
        raise Failed(f"{t['name']}: every evaluation must include the baselines {card['baselines']}; missing {missing}")
    if card["floor"] not in cand_names:
        raise Failed(f"{t['name']}: the floor baseline {card['floor']} must be evaluated")
    plan = None
    if a.split == "test":
        if a.plan is None:
            raise Failed("--split test needs --plan SEQ")
        plan = require_plan(a.plan, t, cs)
    elif a.split != "dev":
        raise Failed("--split must be dev or test")
    work = tempfile.mkdtemp(prefix="exagium-runner-")
    try:
        has_pure = any(c["lane"] == "pure" for c in cs)
        has_fw = any(c["lane"] == "framework" for c in cs)
        timer = os.path.join(work, "timer")
        if has_pure:
            L.build(L.TIMER, timer)
        meter = os.path.join(work, "meter")
        if has_fw:
            build_meter(meter)
        cpu = sorted(os.sched_getaffinity(0))[-1]
        inp = os.path.join(t["dir"], f"{a.split}.in")
        empty = os.path.join(work, "empty.rec")
        open(empty, "wb").close()
        n = card["items"][a.split]
        keys = records.read(os.path.join(t["dir"], f"{a.split}.key"))
        fb_inp = os.path.join(work, "feedback.rec")
        if card.get("feedback"):   # K100: x1,k1,x2,k2,... of the split being scored
            records.write(fb_inp, FB.interleave(records.read(inp), keys))
        res = {}
        for c in cs:
            is_fw = c["lane"] == "framework"
            c["inp"] = fb_inp if is_feedback(c, card) else inp
            w = train(c, t, fw_dirs=fw_dirs)
            if plan and train(c, t, fw_dirs=fw_dirs) != w:
                raise Failed(f"{c['name']}: training does not reproduce byte for byte; the test gate refuses")
            c["weights_path"] = os.path.join(work, f"{c['name']}.weights")
            with open(c["weights_path"], "wb") as wf:
                wf.write(w)
            if is_fw:
                out, ns_init, maxrss_init = predict_timed(c, c["inp"], n, meter, cpu, fw_dirs)
                items = check(t, a.split, out)
                out0, _, maxrss0_init = predict_timed(c, empty, 0, meter, cpu, fw_dirs)
                if out0 != b"":   # F053: with no items there is nothing to answer
                    raise Failed(f"{c['name']}: with N = 0 it must write no records (wrote {len(out0)} bytes)")
                res[c["name"]] = dict(
                    lane="framework",
                    weights_sha256=hashlib.sha256(w).hexdigest(),
                    weights_bytes=len(w),
                    code={f: sha_file(os.path.join(c["dir"], f)) for f in c["files"]},
                    items=items, output_b64=base64.b64encode(out).decode(),
                    instructions=None, ir_n=None, ir_0=None, ir_per_item=None,
                    counter_exit=None, counter_records=None, ns_n=[], ns_0=[],
                    wall_s=ns_init / 1e9, maxrss_kb=max(maxrss_init, maxrss0_init),
                    _maxrss_runs=[maxrss_init, maxrss0_init],
                )
            else:
                c["exe"] = os.path.join(work, f"{c['name']}.infer")
                J.compile_candidate(os.path.join(c["dir"], "infer.c"), c["exe"])   # Q56: never compile candidate code on the host
                out, _ = timed(c, c["inp"], n, timer, cpu)
                items = check(t, a.split, out)
                out0, _ = timed(c, empty, 0, timer, cpu)
                if out0 != b"":   # F053: with no items there is nothing to answer
                    raise Failed(f"{c['name']}: with N = 0 it must write no records (wrote {len(out0)} bytes)")
                rec_dir = a.records or os.path.join(work, "records")
                ir_n, sha_n, rec_n = count(c, c["inp"], n, rec_dir)
                ir_0, sha_0, rec_0 = count(c, empty, 0, rec_dir)
                # F052: the counted run must be the run that was scored, else the instruction count measures another program
                if sha_n != hashlib.sha256(out).hexdigest() or sha_0 != hashlib.sha256(out0).hexdigest():
                    raise Failed(f"{c['name']}: output under the counter differs from the native output")
                why = marginal_problem(ir_n, ir_0)
                if why:
                    raise Failed(f"{c['name']}: {why}")
                res[c["name"]] = dict(
                    lane="pure",
                    weights_sha256=hashlib.sha256(w).hexdigest(), weights_bytes=len(w),
                    code={f: sha_file(os.path.join(c["dir"], f)) for f in c["files"]},
                    items=items, output_b64=base64.b64encode(out).decode(),
                    instructions=ir_n, ir_n=ir_n, ir_0=ir_0, ir_per_item=(ir_n - ir_0) / n,
                    counter_exit=[0, 0], counter_records=[rec_n, rec_0], ns_n=[], ns_0=[],
                )
            if c["inp"] == fb_inp:   # the cut check replaces the reorder check (order is the task)
                cut_in = os.path.join(work, "cut.rec")

                def rerun(k2, c=c, cut_in=cut_in, is_fw=is_fw):
                    records.write(cut_in, FB.interleave(records.read(inp), k2))
                    if is_fw:
                        return records.unpack(predict_timed(c, cut_in, n, meter, cpu, fw_dirs)[0], count=n)
                    return records.unpack(timed(c, cut_in, n, timer, cpu)[0], count=n)
                # a cut at every item (C = n): certain detection for a deterministic infer, 0.5 min extrapolated for n = 2000
                # under bwrap (K143, experiment.yml run 46989399234); 5 cuts missed a half-time cheat 1 run in 32 (K101)
                cuts, flagged = lookahead_check(records.unpack(out, count=n), rerun, keys, n, a.seed, c=n,
                                                alt=alt_key_for(card), budget_s=LOOKAHEAD_BUDGET_S)
                res[c["name"]]["lookahead"] = dict(cuts=cuts, flagged_at=flagged)
                res[c["name"]]["invalid"] = flagged is not None   # a flagged candidate's score is not a result
        rng = random.Random(a.seed)
        order = list(cs)
        rows = records.read(inp)
        perm_in, perm_key = os.path.join(work, "perm.rec"), os.path.join(work, "perm.key")
        base = {c["name"]: records.unpack(base64.b64decode(res[c["name"]]["output_b64"])) for c in cs}

        def run_one_timed(c, path_in, count_n):
            if c["lane"] == "framework":
                o, ns, maxrss = predict_timed(c, path_in, count_n, meter, cpu, fw_dirs)
                res[c["name"]]["_maxrss_runs"].append(maxrss)
                return o, ns
            return timed(c, path_in, count_n, timer, cpu)

        for _ in range(a.rounds):
            rng.shuffle(order)
            # F053: every timed run sees the items in a fresh order, and each item's answer must not change, so a
            # candidate can't recognise the fixed input file and replay stored answers (loop.py's permuted rows)
            perm = rng.sample(range(n), n)
            records.write(perm_in, [rows[i] for i in perm])
            records.write(perm_key, [keys[i] for i in perm])
            for c in order:
                if c["inp"] == fb_inp:   # stream order is the task: time the same interleaved file
                    o, ns = run_one_timed(c, fb_inp, n)
                    if o != base64.b64decode(res[c["name"]]["output_b64"]):
                        raise Failed(f"{c['name']}: a timing run's output differs from the scored run")
                    res[c["name"]]["ns_n"].append(ns)
                    res[c["name"]]["ns_0"].append(run_one_timed(c, empty, 0)[1])
                    continue
                o, ns = run_one_timed(c, perm_in, n)
                try:
                    got = records.unpack(o, count=n)
                except ValueError as e:
                    raise Failed(f"{c['name']}: a timing run's output is malformed: {e}")
                if got != [base[c["name"]][i] for i in perm]:
                    # A verifier-scored task may take a different valid answer (walksat seeds by position); what
                    # must not change is each item's score. A label task's answer is its score, so this covers both.
                    sc = [x["score"] for x in check(t, a.split, o, perm_in, perm_key)]
                    if sc != [res[c["name"]]["items"][i]["score"] for i in perm]:
                        raise Failed(f"{c['name']}: with the items reordered its per-item scores change")
                    res[c["name"]]["reordered_answers_differ"] = True
                res[c["name"]]["ns_n"].append(ns)
                res[c["name"]]["ns_0"].append(run_one_timed(c, empty, 0)[1])
        floor = statistics.fmean(x["score"] for x in res[card["floor"]]["items"])
        floor_lane = res[card["floor"]]["lane"]
        for name, r in res.items():
            r["mean"], r["se"] = mean_se([x["score"] for x in r["items"]])
            r["above_floor"] = (r["mean"] > floor
                                if name != card["floor"] and not r.get("invalid") and r["lane"] == floor_lane
                                else None)
            if r["lane"] == "framework":
                runs = r.pop("_maxrss_runs")
                r["maxrss_kb"] = max(runs)
                if r["ns_n"]:
                    r["wall_s"] = statistics.fmean(r["ns_n"]) / 1e9
                r["ns_per_item"] = (statistics.fmean((x - y) / n for x, y in zip(r["ns_n"], r["ns_0"]))
                                    if r["ns_n"] else None)
                r["ns_per_ir"] = None
            else:
                r["ns_per_item"] = (statistics.fmean((x - y) / n for x, y in zip(r["ns_n"], r["ns_0"]))
                                    if r["ns_n"] else None)
                r["ns_per_ir"] = statistics.fmean(r["ns_n"]) / r["ir_n"] if r["ns_n"] else None
        # F053, reported not enforced: in runner results so far honest trivial baselines (majority, sat-zeros) reach
        # 20-46x the lowest candidate's native ns per counted instruction (startup dominates), so loop.py's band of 30
        # would refuse honest runs. Flag it for a reader; decide on a gate once flagged runs exist.
        pure_rates = [r["ns_per_ir"] for r in res.values() if r.get("ns_per_ir") is not None]
        low = min(pure_rates) if pure_rates else None
        for r in res.values():
            if r.get("ns_per_ir") is not None and low:
                r["ns_per_ir_vs_lowest"] = r["ns_per_ir"] / low
                r["ratio_flag"] = r["ns_per_ir_vs_lowest"] > L.RATIO_BAND
            else:
                r["ns_per_ir_vs_lowest"] = None
                r["ratio_flag"] = False
        lanes = sorted({r["lane"] for r in res.values()})
        out = dict(task=t["name"], split=a.split, n=n, metric=card["metric"], floor=dict(baseline=card["floor"], mean=floor),
                   plan=plan, jail=jail, host=L.versions(), rounds=a.rounds, seed=a.seed,
                   run_id=os.environ.get("GITHUB_RUN_ID", ""), lanes=lanes, digests=digests(t, cs), candidates=res)
        if "framework" in lanes:
            out["lane_policy"] = "framework lane is never ranked against pure lane without an explicit stated rule"
        with open(a.out, "w") as out_fh:
            json.dump(out, out_fh, indent=1, sort_keys=True)
    finally:   # F056: a failed check must not leave candidate binaries and data in /tmp
        shutil.rmtree(work, ignore_errors=True)
    print(f"{t['name']} / {a.split} ({n} items, {card['metric']}; floor {card['floor']} = {floor:.4f}; jail {L.JAIL['mode']})")
    for lane in ("pure", "framework"):
        lane_items = [(name, r) for name, r in res.items() if r["lane"] == lane]
        if not lane_items:
            continue
        if lane == "framework":
            print("  [lane=framework; not ranked against lane=pure]")
        for name, r in sorted(lane_items, key=lambda kv: -kv[1]["mean"]):
            if lane == "pure":
                print(f"  {name:14s} {r['mean']:.4f} ± {r['se'] or 0:.4f}  Ir/item {r['ir_per_item']:10.1f}  "
                      f"ns/item {r['ns_per_item'] or 0:9.1f}  above floor: {r['above_floor']}")
            else:
                print(f"  {name:14s} {r['mean']:.4f} ± {r['se'] or 0:.4f}  wall_s {r['wall_s']:8.4f}  "
                      f"maxrss_kb {r['maxrss_kb']:8d}  lane={r['lane']}")


def marginal_problem(ir_n, ir_0):
    """Audit 2026-11-21 (R4 F2, GLM F054): the run with N items does all the N = 0 run does and more, so it cannot count
    fewer instructions. A candidate that burns instructions only when N = 0 got -250,724 Ir per item and was accepted,
    and a negative cost heads the leaderboard front. None when the pair is possible."""
    if not (isinstance(ir_n, int) and isinstance(ir_0, int)) or ir_0 < 0:
        return f"instruction counts are not counts (N: {ir_n!r}, N = 0: {ir_0!r})"
    if ir_n <= ir_0:
        return f"the run with N items counted {ir_n} instructions, no more than the N = 0 run's {ir_0}: work was moved into the N = 0 run"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("evaluate", "reproduce"):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--task", required=True)
        p.add_argument("--cand", nargs="+", required=True)
        p.add_argument("--out")
        p.add_argument("--framework-dir", action="append", default=None)
        if name == "evaluate":
            p.add_argument("--split", default="dev")
            p.add_argument("--rounds", type=int, default=5)
            p.add_argument("--seed", type=int, default=1)
            p.add_argument("--plan", type=int)
            p.add_argument("--records")
    a = ap.parse_args(argv)
    if a.cmd == "evaluate" and not a.out:
        ap.error("evaluate needs --out")
    try:
        (cmd_evaluate if a.cmd == "evaluate" else cmd_reproduce)(a)
    except Failed as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    except Exception:   # F059: the documented 3, not a bare traceback's 1, so callers can tell a fault from a check
        import traceback
        traceback.print_exc()
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

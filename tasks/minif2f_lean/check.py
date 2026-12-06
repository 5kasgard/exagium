"""Checker for minif2f_lean (queue P34, K147): python3 -I check.py IN KEY OUT -> one {"score": 0 or 1} line per item.

Trusted task code; the candidate's output is untrusted text. Each output record is a tactic proof (UTF-8). It replaces
the item's 'sorry' line (indented two spaces), so the statement cannot change. A proof holding a command-level word
(COMMANDS) is scored 0 unrun: it cannot run commands after the theorem, close it early or redefine anything. That word
filter is only the first, fail-fast layer. K147 (PR #337's review, then the run_tac spoof experiments 47004883958 and
47005412309): a tactic such as run_tac runs arbitrary code, IO included, while Lean elaborates, so nothing Lean prints
or exits with can be believed. The verdict is therefore made in two phases, and only phase 2 can give a 1:

  Phase 1, in runner/jail.py's jail (bubblewrap: no network, no host files, writes only its own temp dir): the lean
  binary, resolved beforehand OUTSIDE the jail with 'lake env' (never lake inside: it forks and writes .lake state),
  compiles the whole file to sub.olean. Nothing it prints or exits with is believed. The one thing that crosses back
  is sub.olean, as a regular file of at most 16 MiB (loop/timer.c's output cap), read without following links, and
  copied to a directory the jail never saw.
  Phase 2, outside the jail in fresh processes: the trusted statement (from the task's input, with its 'sorry') is
  compiled to target.olean (cached per statement), then 'safe_verify target.olean sub.olean' (GasStationManager/
  SafeVerify, pinned in lean_source.py) replays every declaration of both files through the kernel
  (Environment.replay), requires the target's theorem in the submission with the same name and type, refuses
  unsafe/partial constants and requires only propext, Classical.choice and Quot.sound. Score 1 only if safe_verify
  exits 0 and says it passed. That rules out sorry (sorryAx), added axioms, native_decide (Lean.ofReduceBool), an
  early '#exit', a closed-early or retyped theorem, a forged olean, and any proof that spoofs Lean's output.

Gap, stated: phase 1 runs lean without runner/jail.py's seccomp filter (the filter refuses clone, and Lean's task manager
needs threads), as the jail's own gcc does; the namespaces (no network, no host files), the rlimits (8 GiB address space,
1 GiB per file, CPU seconds) and no_new_privs still apply. Confine mode (Landlock only, without the filter, so with
sockets) cannot give 'no network', so the checker refuses to run unless bubblewrap is the jail. The toolchain, Mathlib,
the project and safe_verify come from lean_source.CACHE (tasks/build.py --only minif2f_lean); if they are missing the
checker fails closed.
"""
import concurrent.futures as cf, hashlib, json, os, re, resource, shutil, stat, subprocess, sys, tempfile, threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lean_source as S  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLEAN_CAP = 16 * 1024 * 1024   # bytes of sub.olean that may cross back from the jail: loop/timer.c's 16 MiB output cap (K147)
# K127 run 46842524263 measured 9.5 GiB of Mathlib .olean files (mmap-ed into virtual address space by lean), and
# CI run 47639247637 showed runner/jail.py's 8 GiB RLIMIT_AS aborted phase-1 lean during import before elaboration.
# Lean 4's allocator/mmap reserves multi-GiB virtual arenas while physical RAM stays bounded by the runner VM.
LEAN_LIMITS = dict(as_bytes=64 << 30, fsize=1 << 30, nofile=4096)
TARGET_TIMEOUT = 120   # seconds: compiling a trusted statement (outside the jail)
VERIFY_TIMEOUT = 120   # seconds: safe_verify imports Mathlib twice and replays both files
PASSED = "SafeVerify check passed."   # safe_verify's own last line (Main.lean at the pinned commit), on stderr
LOCK = threading.RLock()
STATE = {"jail": None, "ready": False, "tools": None}


def _lean_limits():
    lim = dict(LEAN_LIMITS)
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard > 0:
        lim["nofile"] = min(lim["nofile"], hard)
    return lim

STANDARD = {"propext", "Classical.choice", "Quot.sound"}
# Run 47705084479: WORKERS=4 concurrent safe_verify processes (each importing Mathlib twice and replaying) OOM-killed
# the 16 GiB ubuntu-24.04 runner VM at 6m02s, whereas phase-1 lean mmaps shared .oleans (run 47000293909). Cap total
# workers at 2 and serialize phase2 via PHASE2_LOCK so at most 1 safe_verify + 1 lean (~6.5 GiB RSS) run concurrently.
WORKERS = 2
PHASE2_LOCK = threading.Lock()
ITEM_TIMEOUT = 60      # seconds per item: Mathlib import load is seconds (500 statements elaborated in 10.7 s, run 46843018314); Lean heartbeat limits bound each proof
# A proof is tactics only. Command-level words would let it run commands after the theorem (print a fake axioms line,
# redefine '#print axioms' with macro_rules, change options): independent review of PR #337, finding 1-2. Refused as
# whole words anywhere in the text; 'set_option ... in' inside tactics stays allowed except debug.* options.
COMMANDS = re.compile(r"(?<![\w.'])(#[A-Za-z_]+|macro|macro_rules|elab|elab_rules|syntax|declare_syntax_cat|notation|"
                      r"infix|infixl|infixr|prefix|postfix|initialize|builtin_initialize|run_cmd|run_elab|run_meta|"
                      r"attribute|instance|axiom|opaque|def|theorem|lemma|abbrev|structure|class|inductive|namespace|"
                      r"section|variable|universe|unsafe|implemented_by|extern|import|debug\.[\w.]+)(?![\w'])")


def records(path):
    b, i, out = open(path, "rb").read(), 0, []
    while i < len(b):
        n = int.from_bytes(b[i:i + 4], "little")
        out.append(b[i + 4:i + 4 + n]); i += 4 + n
    return out


def compose(stmt, proof):
    """-> (text with the proof in its slot and '#print axioms' after it, theorem name, line of the print), or None if
    the output may not be used as a proof."""
    if stmt.count(S.SLOT + "\n") != 1 or not stmt.endswith(S.SLOT + "\n") or not proof.strip() or "\x00" in proof:
        return None
    if COMMANDS.search(proof):
        return None
    name = re.search(r"^theorem\s+(\S+)", stmt, re.M).group(1)
    body = "\n".join("  " + line for line in proof.splitlines())
    text = stmt[:-len(S.SLOT) - 1] + body + f"\n\n#print axioms {name}\n"
    return text, name, text.count("\n")   # the print is the last line


def verdict(messages, exit_code, name, print_line):
    """1 if Lean proved the theorem with only the standard axioms. MESSAGES are Lean's --json messages; only the one
    reported on the appended print's own line counts, and there must be exactly one."""
    if exit_code != 0 or any(m.get("severity") == "error" for m in messages):
        return 0
    at = [m for m in messages if (m.get("pos") or {}).get("line") == print_line]
    if len(at) != 1:
        return 0
    data = str(at[0].get("data", ""))
    if data.strip() == f"'{name}' does not depend on any axioms":
        return 1
    m = re.fullmatch(rf"\s*'{re.escape(name)}' depends on axioms: \[(.*?)\]\s*", data, re.S)
    return int(bool(m) and {a.strip() for a in m.group(1).split(",") if a.strip()} <= STANDARD)


def parse(output):
    out = []
    for line in output.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if isinstance(m, dict) and "severity" in m:
            out.append(m)
    return out


def run_lean(text, work):
    """LEGACY, not used by score(): one unjailed 'lake env lean --json' run, kept for the earlier experiments
    (minif2f_lean_spoof4/5, check2, task) that call it to show what Lean itself reports. Its output decides nothing."""
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=work, delete=False, encoding="utf-8") as f:
        f.write(text)
    try:
        r = subprocess.run(["lake", "env", "lean", "--json", f.name], cwd=S.PROJECT, env=S.env(), capture_output=True,
                           text=True, timeout=ITEM_TIMEOUT)
        return r.returncode, parse(r.stdout)
    except subprocess.TimeoutExpired:
        return None, []
    finally:
        os.unlink(f.name)


def jail_mod():
    """runner/jail.py, imported on first use (it pulls in loop.py and sets limits)."""
    with LOCK:
        if STATE["jail"] is None:
            r = os.path.join(REPO, "runner")
            if r not in sys.path:
                sys.path.append(r)
            import jail
            STATE["jail"] = jail
        return STATE["jail"]


def ensure_jail():
    """Pick and prove the jail once (fail closed), and refuse anything but bubblewrap: phase 1 runs without the seccomp
    filter, so only a network namespace denies the candidate's code sockets."""
    J = jail_mod()
    with LOCK:
        if not STATE["ready"]:
            J.check()
            if J.L.JAIL["mode"] != "bwrap":
                raise J.L.Failed("phase 1 needs bubblewrap (a network namespace); the jail here is "
                                 f"{J.L.JAIL['mode']!r}: {J.L.JAIL['bwrap_error']}")
            STATE["ready"] = True
    return J


def resolve():
    """The lean binary, its search path and safe_verify, resolved once OUTSIDE any jail by 'lake env' in the project.
    Lake runs here only, on trusted input, to print its environment; it never runs in the jail or on a candidate's file."""
    r = subprocess.run(["lake", "env", "printenv", "-0"], cwd=S.PROJECT, env=S.env(), capture_output=True, timeout=120)
    if r.returncode:
        raise RuntimeError(f"lake env failed ({r.returncode}): {r.stderr.decode(errors='replace')[-300:]}")
    return tools_from_env(dict(kv.split("=", 1) for kv in r.stdout.decode(errors="replace").split("\0") if "=" in kv))


def tools_from_env(e, safe_verify=None):
    sysroot = e.get("LEAN_SYSROOT")
    lean = os.path.join(sysroot, "bin", "lean") if sysroot else shutil.which("lean", path=e.get("PATH", ""))
    if not lean:
        raise RuntimeError("lake env gave no lean")
    lean = os.path.realpath(lean)
    sysroot = sysroot or os.path.dirname(os.path.dirname(lean))
    lean_path = [p for p in e.get("LEAN_PATH", "").split(os.pathsep) if p]
    sv = safe_verify or S.SAFE_VERIFY
    for what, p in [("lean", lean)] + [("LEAN_PATH entry", q) for q in lean_path]:
        if not os.path.isabs(p):
            raise RuntimeError(f"{what} {p!r} is not an absolute path")
    if not lean_path:
        raise RuntimeError("lake env gave no LEAN_PATH")
    return dict(lean=lean, sysroot=sysroot, lean_path=lean_path, ld_library_path=e.get("LD_LIBRARY_PATH", ""),
                safe_verify=sv)


def get_tools():
    with LOCK:
        if STATE["tools"] is None:
            t = resolve()
            t["lean_path"] = [p for p in t["lean_path"] if os.path.isdir(p)]   # lake lists dirs nothing was built into
            if not t["lean_path"]:
                raise RuntimeError("no LEAN_PATH directory exists: run tasks/build.py --only minif2f_lean")
            for p in (t["lean"], t["safe_verify"]):
                if not os.access(p, os.X_OK):
                    raise RuntimeError(f"{p} is missing or not executable: run tasks/build.py --only minif2f_lean")
            STATE["tools"] = t
        return STATE["tools"]


def tool_env(tools):
    """The environment for trusted lean and safe_verify processes outside the jail: no elan, no lake, nothing else."""
    e = {"PATH": os.path.join(tools["sysroot"], "bin") + os.pathsep + "/usr/bin:/bin", "LC_ALL": "C",
         "LEAN_PATH": os.pathsep.join(tools["lean_path"])}
    if tools["ld_library_path"]:
        e["LD_LIBRARY_PATH"] = tools["ld_library_path"]
    return e


def phase1_command(tools):
    """-> (cmd, binds) for runner/jail.py's jail(): the resolved lean binary itself (no lake, no shell) compiles
    /w/sub.lean to /w/sub.olean. /w is the only writable place; the toolchain and every LEAN_PATH directory are bound
    read-only at their own paths (the project's .lake state, its sources and its other files are not visible)."""
    env = ["LEAN_PATH=" + os.pathsep.join(tools["lean_path"])]
    if tools["ld_library_path"]:
        env.append("LD_LIBRARY_PATH=" + tools["ld_library_path"])
    cmd = ["/usr/bin/env", *env, tools["lean"], "-o", "/w/sub.olean", "/w/sub.lean"]
    ld_dirs = [d for d in (tools["ld_library_path"] or "").split(os.pathsep) if os.path.isabs(d) and os.path.isdir(d)]
    ro = []
    for p in [tools["sysroot"], *tools["lean_path"], *ld_dirs]:
        if p not in ro:
            ro.append(p)
    return cmd, [(p, p, False) for p in ro]


def take_olean(src, dst, cap=OLEAN_CAP):
    """Copy the jail's sub.olean to DST (outside the jail) and say whether it may be used: it must be a regular file (opened
    without following a link, so a symlink or a FIFO the jail left there is refused), non-empty, and at most CAP bytes,
    counted on what is read, not on what stat claims. Nothing else about the file is believed."""
    try:
        fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size == 0 or st.st_size > cap:
            return False
        data = b""
        while len(data) <= cap:
            chunk = os.read(fd, min(1 << 20, cap + 1 - len(data)))
            if not chunk:
                break
            data += chunk
    except OSError:
        return False
    finally:
        os.close(fd)
    if not data or len(data) > cap:
        return False
    with open(dst, "wb") as f:
        f.write(data)
    return True


def phase1(text, tools, item, jail=None, diag=None):
    """Compile TEXT in the jail; -> path of a trusted copy of sub.olean in ITEM, or None. The jail's stdout, stderr and
    exit code are never used to grant anything (a non-zero exit only refuses: a failed compile has no proof to check)."""
    J = jail or ensure_jail()
    box = os.path.join(item, "jail")
    os.mkdir(box)
    with open(os.path.join(box, "sub.lean"), "w", encoding="utf-8") as f:
        f.write(text)
    cmd, binds = phase1_command(tools)
    try:
        r = J.jail(cmd, [(box, "/w", True)] + binds, ITEM_TIMEOUT, cwd="/w", seccomp=False, limits=_lean_limits())
    except subprocess.TimeoutExpired:
        if isinstance(diag, dict):
            diag["exit"] = "timeout"
            diag["stderr_tail"] = ""
        return None
    if isinstance(diag, dict):
        diag["exit"] = r.returncode
        err = r.stderr.decode(errors="replace") if isinstance(r.stderr, bytes) else str(r.stderr or "")
        diag["stderr_tail"] = err[-400:]
    if r.returncode != 0:
        return None
    dst = os.path.join(item, "sub.olean")   # outside the jail's directory
    return dst if take_olean(os.path.join(box, "sub.olean"), dst) else None


def valid_statement(stmt):
    return stmt.count(S.SLOT + "\n") == 1 and stmt.endswith(S.SLOT + "\n") and "\x00" not in stmt


def target_olean(stmt, tools):
    """The trusted statement (from the task's input, its slot still 'sorry') compiled outside the jail to a .olean, cached
    in lean_source.TARGETS by the statement's hash and the lean binary. -> path or None."""
    if not valid_statement(stmt):
        return None
    key = hashlib.sha256(("\0".join([tools["lean"], stmt])).encode("utf-8")).hexdigest()
    out = os.path.join(S.TARGETS, key + ".olean")
    if os.path.isfile(out) and os.path.getsize(out) > 0:
        return out
    os.makedirs(S.TARGETS, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="target-") as d:
        src, olean = os.path.join(d, "target.lean"), os.path.join(d, "target.olean")
        with open(src, "w", encoding="utf-8") as f:
            f.write(stmt)
        try:
            r = subprocess.run([tools["lean"], "-o", olean, src], cwd=d, env=tool_env(tools), capture_output=True,
                               timeout=TARGET_TIMEOUT)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode or not os.path.isfile(olean):
            return None
        tmp = out + f".{os.getpid()}.{threading.get_ident()}.tmp"
        shutil.copyfile(olean, tmp)
        os.replace(tmp, out)   # atomic: another worker may be writing the same statement
    return out


def safe_verify_ok(returncode, stderr):
    """safe_verify's verdict: exit 0 and its own closing line (exit 0 alone is not enough), no reported problem."""
    return returncode == 0 and PASSED in stderr and "Found a problem" not in stderr


def phase2(target, sub, tools, item):
    """'safe_verify target.olean sub.olean' in a fresh process outside the jail, from the item's directory."""
    try:
        with PHASE2_LOCK:
            r = subprocess.run([tools["safe_verify"], "--disallow-partial", target, sub], cwd=item, env=tool_env(tools),
                               capture_output=True, text=True, errors="replace", timeout=VERIFY_TIMEOUT)
    except subprocess.TimeoutExpired:
        return 0
    return int(safe_verify_ok(r.returncode, r.stderr))


def verify(stmt, text, work, tools=None, jail=None):
    """1 if TEXT (the statement with a proof in its slot) compiles in the jail to an olean that safe_verify accepts against
    STMT's own trusted olean. TEXT is not inspected here: compose()'s filter is the caller's first layer."""
    if not valid_statement(stmt):
        return 0
    tools = tools or get_tools()
    item = tempfile.mkdtemp(prefix="item-", dir=work)
    try:
        sub = phase1(text, tools, item, jail)
        if sub is None:
            return 0
        target = target_olean(stmt, tools)
        return 0 if target is None else phase2(target, sub, tools, item)
    finally:
        shutil.rmtree(item, ignore_errors=True)


def score(stmt, proof, work, tools=None, jail=None):
    c = compose(stmt, proof)
    if c is None:
        return 0
    return verify(stmt, c[0], work, tools, jail)


def main(a):
    if not os.path.exists(os.path.join(S.env()["ELAN_HOME"], "bin", "lake")) or not os.path.isdir(S.PROJECT) \
            or not os.access(S.SAFE_VERIFY, os.X_OK):
        print(f"toolchain, project or safe_verify missing in {S.CACHE}: run tasks/build.py --only minif2f_lean", file=sys.stderr)
        return 2
    ins, outs = records(a[0]), records(a[2])
    if len(ins) != len(outs):
        print("item counts differ", file=sys.stderr)
        return 2
    try:
        tools = get_tools()
        ensure_jail()
    except Exception as e:   # fail closed: no jail or no tools, no scores
        print(f"checker cannot run here: {e}", file=sys.stderr)
        return 2
    work = tempfile.mkdtemp(prefix="leancheck-")
    try:
        with cf.ThreadPoolExecutor(WORKERS) as ex:
            scores = list(ex.map(lambda p: score(p[0].decode("utf-8"), p[1].decode("utf-8", "replace"), work, tools),
                                 zip(ins, outs)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for s in scores:
        print(json.dumps({"score": s}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

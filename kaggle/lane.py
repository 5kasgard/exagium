"""Run one job on Kaggle and bring its output back (the Forge's GPU lane; owner 2026-12-08).

    python3 -I kaggle/lane.py JOB OUT_DIR [--input FILE.json] [--accelerator NvidiaTeslaT4|none] [--timeout S] [--wait S]
                              [--dry]

JOB is a folder under kaggle/jobs/ holding script.py. It runs as a private Kaggle kernel with internet on, and GPU on
unless --accelerator none (a free CPU kernel: the lane's no-quota probe). Whatever it writes to /kaggle/working comes
back to OUT_DIR/output. --input embeds a JSON file into the script (Kaggle uploads only the code file), replacing the
literal __FORGE_INPUT_B64__. Needs the kaggle CLI and KAGGLE_USERNAME / KAGGLE_KEY. OUT_DIR/run.json records the result.
Exit: 0 complete with output, 2 push failed / kernel errored or cancelled / no output, 3 gave up waiting, 1 bad use.
"""
import argparse, base64, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
PLACEHOLDER = "__FORGE_INPUT_B64__"
DONE, FAILED, WAITING, UNKNOWN = "complete", "failed", "waiting", "unknown"
# kaggle 2.2.5 prints '<id> has status "KernelWorkerStatus.<NAME>"' (kaggle_api_extended.py, kernels_status_cli);
# the names are its KernelWorkerStatus enum. Anything else (API errors, reworded output) is UNKNOWN, never an ending.
STATUS = re.compile(r'has status "(?:KernelWorkerStatus\.)?([A-Z_]+)"')
NAMES = {"COMPLETE": DONE, "ERROR": FAILED, "CANCEL_REQUESTED": FAILED, "CANCEL_ACKNOWLEDGED": FAILED,
         "QUEUED": WAITING, "RUNNING": WAITING, "NEW_SCRIPT": WAITING}
MAX_UNKNOWN = 10   # consecutive unparseable polls (10 min at one a minute) before giving up: a guess, not measured


def slug(job):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,40}", job):
        raise SystemExit(f"bad job name {job!r}")
    return "forge-" + job.replace("_", "-")


def build(job, kdir, username, accelerator, input_path=None):
    """Write the kernel folder Kaggle pushes: script.py (input embedded) and kernel-metadata.json."""
    code = Path(HERE, "jobs", job, "script.py").read_text(encoding="utf-8")
    if input_path:
        if PLACEHOLDER not in code:
            raise SystemExit(f"jobs/{job}/script.py has no {PLACEHOLDER} to take --input")
        raw = Path(input_path).read_bytes()
        json.loads(raw)   # must be JSON
        code = code.replace(PLACEHOLDER, base64.b64encode(raw).decode())
    os.makedirs(kdir, exist_ok=True)
    Path(kdir, "script.py").write_text(code, encoding="utf-8")
    gpu = accelerator != "none"
    meta = {"id": f"{username}/{slug(job)}", "title": slug(job), "code_file": "script.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    if gpu:
        meta["machine_shape"] = accelerator
    Path(kdir, "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def state(status_text):
    m = STATUS.search(status_text)
    return NAMES.get(m.group(1), UNKNOWN) if m else UNKNOWN


def pushed(push_stdout):
    """kaggle 2.2.5 prints 'Kernel push error: ...' and still exits 0 (kernels_push_cli); success prints a version URL."""
    return "push error" not in push_stdout.lower() and "successfully pushed" in push_stdout.lower()


ENV = None   # the environment the CLI runs with; set by choose_auth() once the push shows which credential works


def shape(value):
    """What kind of credential a value looks like, without revealing it: Kaggle's legacy keys are 32 hex characters;
    newer API tokens are not (an assumption from the legacy kaggle.json format, recorded with the outcome)."""
    v = value or ""
    if not v:
        return "empty"
    kind = "legacy-like (32 hex)" if re.fullmatch(r"[0-9a-f]{32}", v) else "token-like"
    return f"{kind}, {len(v)} chars"


def auth_envs(environ):
    """Environments to try, in order. kaggle 2.2.5 tries KAGGLE_API_TOKEN first and, when Kaggle does not accept it as a
    token, falls back to the legacy USERNAME + KEY pair (kaggle_api_extended.py authenticate). A new-style token saved
    in the KAGGLE_API_KEY secret works only on the token path, so the key is also offered as a token."""
    base = dict(environ)
    out = []
    if base.get("KAGGLE_API_TOKEN"):
        out.append(("token", base))
    elif base.get("KAGGLE_KEY"):
        out.append(("key-as-token", {**base, "KAGGLE_API_TOKEN": base["KAGGLE_KEY"]}))
    if base.get("KAGGLE_KEY"):
        legacy = {k: v for k, v in base.items() if k != "KAGGLE_API_TOKEN"}
        out.append(("legacy", legacy))
    return out


def kaggle(*args, timeout=120):
    try:
        return subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout, env=ENV)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 124, "", f"timed out after {timeout}s")


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out")
    ap.add_argument("--input")
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    # Limits (AGENTS.md: each cites its source). Kaggle allows 12 h per session (Kaggle notebook docs, quoted by
    # gpuperhour.com 2026-09-21); 7200 s per run is a guess sized for a test job, raise it per job. The poll must end
    # well inside kaggle.yml's 175-minute job timeout: 8400 s (140 min) leaves 35 min for setup, push and download.
    ap.add_argument("--timeout", type=int, default=7200, help="kernel run limit, seconds (guess, see above)")
    ap.add_argument("--wait", type=int, default=8400, help="how long to poll here, seconds")
    ap.add_argument("--dry", action="store_true", help="build the kernel folder only: no push, no quota spent")
    # Run 48241052520 (2026-12-09): the poll gave up at 8414 s with the kernel still RUNNING past its 7200 s -t limit,
    # and a second push would restart it and spend its GPU hours again. --fetch pushes nothing: it polls the job's
    # existing kernel and downloads its output (Kaggle keeps a kernel's latest output until the next push).
    ap.add_argument("--fetch", action="store_true", help="no push: wait for the job's existing kernel, get its output")
    a = ap.parse_args(argv)
    user = os.environ.get("KAGGLE_USERNAME") or ("dry-run" if a.dry else None)
    # kaggle 2.2.5 authenticates with KAGGLE_API_TOKEN first, then the legacy KAGGLE_USERNAME + KAGGLE_KEY pair
    if not a.dry and not (os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")):
        print("neither KAGGLE_API_TOKEN nor KAGGLE_KEY is set"); return 1
    if not user:
        print("KAGGLE_USERNAME not set (it names the kernel)"); return 1
    os.makedirs(a.out, exist_ok=True)
    kdir = os.path.join(a.out, "kernel")
    meta = build(a.job, kdir, user, a.accelerator, a.input)
    if a.dry:   # AGENTS.md: a new path runs once with no cost first (and accelerator=none is the free live probe)
        compile(Path(kdir, "script.py").read_text(encoding="utf-8"), "script.py", "exec")
        print(json.dumps(meta)); return 0
    rec = {"kernel": meta["id"], "accelerator": a.accelerator, "state": None, "last_status": "", "polls": 0}

    def finish(state_, code):
        rec["state"] = state_
        Path(a.out, "run.json").write_text(json.dumps(rec, indent=1))
        shutil.rmtree(kdir, ignore_errors=True)
        return code

    args = ["kernels", "push", "-p", kdir, "-t", str(a.timeout)] + (["--accelerator", a.accelerator] if a.accelerator != "none" else [])
    if a.fetch:
        args = ["kernels", "status", meta["id"]]
    global ENV
    rec["credential_shapes"] = {k: shape(os.environ.get(k)) for k in ("KAGGLE_API_TOKEN", "KAGGLE_KEY")}
    rec["auth_tried"] = []
    for mode, env in auth_envs(os.environ):
        ENV = env
        r = kaggle(*args, timeout=300)
        rec["auth_tried"].append(mode)
        if r.returncode == 0 and (a.fetch or pushed(r.stdout)):   # fetch: an unparseable status still polls (UNKNOWN)
            break   # accepted. Any failure moves on: a refused token can also surface as a 401 traceback, not text
    rec["auth"] = rec["auth_tried"][-1]
    print("credentials:", rec["credential_shapes"], "tried:", rec["auth_tried"])
    full = (r.stdout + r.stderr).strip()
    rec["push"] = full if len(full) <= 1200 else full[:600] + " ... " + full[-600:]   # the cause is often in the first line
    print(rec["push"])
    if a.fetch:
        if r.returncode != 0:
            return finish("status_failed", 2)
        st = state(r.stdout)
        # which kernel run this output belongs to: the fetch saves the job's latest version, whatever pushed it
        rec["fetch"] = {"first_status": full[-300:], "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    elif r.returncode != 0 or not pushed(r.stdout):
        return finish("push_failed", 2)
    else:
        st = WAITING
    t0, unknown = time.time(), 0
    while st not in (DONE, FAILED) and time.time() - t0 < a.wait:   # UNKNOWN keeps polling up to MAX_UNKNOWN
        time.sleep(60)
        s = kaggle("kernels", "status", meta["id"])
        rec["last_status"] = (s.stdout + s.stderr).strip()[-300:]
        rec["polls"] += 1
        st = state(s.stdout)
        print(f"{int(time.time() - t0)}s: {rec['last_status'][-160:]}", flush=True)
        unknown = unknown + 1 if st == UNKNOWN else 0
        if st in (DONE, FAILED) or unknown >= MAX_UNKNOWN:
            break
    rec["wall_s"] = round(time.time() - t0)
    got = os.path.join(a.out, "output")
    os.makedirs(got, exist_ok=True)
    o = kaggle("kernels", "output", meta["id"], "-p", got, timeout=600)   # logs and files, also after an error
    rec["output_rc"] = o.returncode
    rec["output_files"] = sorted(os.listdir(got))
    if st == DONE:
        return finish(DONE, 0 if o.returncode == 0 and rec["output_files"] else 2)
    if st == FAILED:
        return finish(FAILED, 2)
    return finish("gave_up_unknown" if unknown >= MAX_UNKNOWN else "timeout", 3)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

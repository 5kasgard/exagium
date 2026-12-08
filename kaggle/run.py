"""Run one job on Kaggle's free GPUs and bring its output back (the Forge's GPU lane; owner 2026-12-08).

    python3 -I kaggle/run.py JOB OUT_DIR [--input FILE.json] [--accelerator NvidiaTeslaT4] [--timeout 7200] [--wait 9000]

JOB is a folder under kaggle/jobs/ holding script.py. The script runs on Kaggle as a private kernel with GPU and
internet on; whatever it writes to /kaggle/working comes back to OUT_DIR. --input embeds a JSON file into the script
(Kaggle uploads only the code file), replacing the literal __FORGE_INPUT_B64__. Needs the kaggle CLI and
KAGGLE_USERNAME / KAGGLE_KEY in the environment. Quota: Kaggle's floating weekly GPU allowance (about 30 h), 12 h per
session. Exit: 0 complete, 2 the kernel errored or was cancelled, 3 timed out waiting, 1 bad use.
"""
import argparse, base64, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PLACEHOLDER = "__FORGE_INPUT_B64__"
DONE, FAILED, WAITING = "complete", "failed", "waiting"


def slug(job):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_]{0,40}", job):
        raise SystemExit(f"bad job name {job!r}")
    return "forge-" + job.replace("_", "-")


def build(job, kdir, username, accelerator, input_path=None):
    """Write the kernel folder Kaggle pushes: script.py (input embedded) and kernel-metadata.json."""
    src = os.path.join(HERE, "jobs", job, "script.py")
    with open(src, encoding="utf-8") as fh:
        code = fh.read()
    if input_path:
        if PLACEHOLDER not in code:
            raise SystemExit(f"{src} has no {PLACEHOLDER} to take --input")
        with open(input_path, "rb") as fh:
            json.loads(fh.read())   # must be JSON
            fh.seek(0)
            code = code.replace(PLACEHOLDER, base64.b64encode(fh.read()).decode())
    os.makedirs(kdir, exist_ok=True)
    with open(os.path.join(kdir, "script.py"), "w", encoding="utf-8") as fh:
        fh.write(code)
    meta = {"id": f"{username}/{slug(job)}", "title": slug(job), "code_file": "script.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": accelerator, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    with open(os.path.join(kdir, "kernel-metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def state(status_text):
    """Map `kaggle kernels status` output to complete / failed / waiting. Unknown text is waiting, so a reworded
    message cannot end a run early; the --wait deadline bounds it."""
    t = status_text.lower()
    if "complete" in t:
        return DONE
    if "error" in t or "cancel" in t:
        return FAILED
    return WAITING


def kaggle(*args, timeout=120):
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out")
    ap.add_argument("--input")
    ap.add_argument("--accelerator", default="NvidiaTeslaT4")
    # Limits (AGENTS.md: each cites its source). Kaggle allows 12 h per GPU session (Kaggle's notebook docs, as quoted
    # by gpuperhour.com 2026-09-21); 7200 s per run is a guess sized for a test job, raise it per job. The poll must end
    # inside the Actions job's 360-minute cap (GitHub docs); 9000 s leaves room for push and output download.
    ap.add_argument("--timeout", type=int, default=7200, help="kernel run limit, seconds (guess, see above)")
    ap.add_argument("--wait", type=int, default=9000, help="how long to poll here, seconds")
    ap.add_argument("--dry", action="store_true", help="build the kernel folder only: no push, no quota spent")
    a = ap.parse_args(argv)
    user = os.environ.get("KAGGLE_USERNAME") or ("dry-run" if a.dry else None)
    if not user or not (a.dry or os.environ.get("KAGGLE_KEY")):
        print("KAGGLE_USERNAME / KAGGLE_KEY not set"); return 1
    kdir = os.path.join(a.out, "kernel")
    meta = build(a.job, kdir, user, a.accelerator, a.input)
    if a.dry:   # AGENTS.md: a new workflow path runs once with no cost first
        from pathlib import Path
        compile(Path(kdir, "script.py").read_text(encoding="utf-8"), "script.py", "exec")
        print(json.dumps(meta)); return 0
    r = kaggle("kernels", "push", "-p", kdir, "-t", str(a.timeout), "--accelerator", a.accelerator, timeout=300)
    print(r.stdout.strip()[-500:], r.stderr.strip()[-500:])
    if r.returncode != 0:
        return 2
    t0, last = time.time(), ""
    while time.time() - t0 < a.wait:
        time.sleep(60)
        s = kaggle("kernels", "status", meta["id"])
        last = (s.stdout + s.stderr).strip()
        st = state(last)
        print(f"{int(time.time() - t0)}s: {last[-200:]}", flush=True)
        if st != WAITING:
            break
    else:
        st = None
    got = os.path.join(a.out, "output")
    os.makedirs(got, exist_ok=True)
    o = kaggle("kernels", "output", meta["id"], "-p", got, timeout=600)   # logs and files, also after an error
    print(o.stdout.strip()[-300:], o.stderr.strip()[-300:])
    with open(os.path.join(a.out, "run.json"), "w") as fh:
        json.dump({"kernel": meta["id"], "accelerator": a.accelerator, "state": st or "timeout", "last_status": last,
                   "wall_s": round(time.time() - t0)}, fh, indent=1)
    shutil.rmtree(kdir, ignore_errors=True)   # the embedded input is in the output record if the job wants it
    return {DONE: 0, FAILED: 2, None: 3}[st]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

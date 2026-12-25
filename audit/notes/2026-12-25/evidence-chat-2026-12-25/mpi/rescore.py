"""Score every batch that holds a program lost to M_PI again (propose.yml rescore=<run>): no model calls. At most W at once; the state file makes it resumable."""
import json, os, subprocess, sys, time
W, S = 5, "/home/claude/forge/risk/glm/rescore.json"
env = {k: v for k, v in os.environ.items() if k != "GH_TOKEN"}
R = "repos/5kasgard/exagium/actions"
def gh(*a):
    r = subprocess.run(["gh", "api", *a], capture_output=True, text=True, env=env)
    if r.returncode: raise RuntimeError((r.stderr or r.stdout)[-300:])
    return r.stdout
died = json.load(open("/home/claude/forge/risk/glm/mpi_count.json"))["died"]
batches = sorted({n.split("-")[1] for n in died}, reverse=True)
st = json.load(open(S)) if os.path.exists(S) else {"51655906132": dict(run=51694157604, end="success")}
save = lambda: json.dump(st, open(S, "w"), indent=0)
while True:
    for b, x in st.items():
        if not x.get("end"):
            try: s, c = gh(f"{R}/runs/{x['run']}", "-q", '"\\(.status) \\(.conclusion)"').split()
            except Exception as e: print("poll", b, e, flush=True); continue
            if s == "completed": x["end"] = c; print(time.strftime("%T", time.gmtime()), b, x["run"], c, flush=True)
    save()
    todo, busy = [b for b in batches if b not in st], sum(not x.get("end") for x in st.values())
    if not todo and not busy: break
    while todo and busy < W:
        b = todo.pop(0)
        try: out = json.loads(gh("-X", "POST", f"{R}/workflows/propose.yml/dispatches", "-f", "ref=main", "-f", f"inputs[rescore]={b}", "-f", "inputs[n]=3", "-F", "return_run_details=true"))
        except Exception as e: print("dispatch", b, e, flush=True); break
        st[b] = dict(run=out["workflow_run_id"]); busy += 1; save(); print(time.strftime("%T", time.gmtime()), "started", b, out["workflow_run_id"], flush=True); time.sleep(8)
    time.sleep(30)
print("done", {c: sum(x["end"] == c for x in st.values()) for c in {x["end"] for x in st.values()}})

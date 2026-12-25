import json, sys, copy, re
sys.path[:0] = ["/home/claude/forge/wt/blockers/worker", "/home/claude/forge/wt/blockers/router"]
import tier as TI
q = json.load(open("/home/claude/forge/risk/queue_now.json")); I = {i["id"]: i for i in q["items"]}
qf = copy.deepcopy(q); k = next(i for i in qf["items"] if i["id"] == "K381"); k["runs"] = (k.get("runs") or []) + [{"worker": "drain-script-run1"}]
def diff(n): return "\n".join(f"--- {x['filename']}\n{x.get('patch', '')}" for x in TI.pr_files(n))
D = {n: diff(n) for n in (746, 748)}
for f, n in (("01", 746), ("02", 748), ("03", 746)):
    i = I["K382"]; open(f"p/{f}.txt", "w").write(TI.CODE_PROMPT.format(title=i["title"], next=TI.CJ.spec(i)[:1500], blockers=TI.blockers(i, qf), diff=D[n][:TI.DIFF_SEEN]))
old = {re.search(r"^BLOCKERS.*$", open(f"/home/claude/forge/risk/haiku2/p/{j:02d}.txt").read(), re.M).group(0) for j in (4, 12)}
print("line for done blockers unchanged:", {TI.blockers(I[x], q).strip() for x in ("K149", "K382")} == old); print(TI.blockers(I["K382"], qf).strip()[:330])
